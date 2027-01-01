"""The models the benchmark uses and how they are called."""
import inspect
import io
import json
import tempfile
import threading
import types
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from tests import test_benchmark  # noqa: F401  (stubs settings if missing)
from benchmark import __main__ as cli
from benchmark import compare, estimate, retrieval
from benchmark.meter import PRICES, Meter, OverLimit, price
from simulation_engine import gpt_structure

AGENT = "mlx-community/Qwen2-7B-Instruct-4bit"
JUDGE, LUNA = "gpt-6.1-terra", "gpt-6-luna"


class DefaultsTest(unittest.TestCase):
  def test_page_comparisons_use_qwen2_agents_and_a_terra_judge(self):
    for function in (compare.compare, retrieval.compare_retrieval,
                     estimate.estimate):
      with self.subTest(function.__name__):
        given = inspect.signature(function).parameters
        self.assertEqual((given["model"].default, given["judge_model"].default),
                         (AGENT, JUDGE))

  def test_run_command_uses_qwen2_agents_and_a_terra_judge(self):
    with mock.patch.object(cli, "cmd_run") as ran, \
        mock.patch("sys.argv", ["benchmark", "run"]), \
        redirect_stdout(io.StringIO()):
      cli.main()
    args = ran.call_args.args[0]
    self.assertEqual((args.model, args.judge_model), (AGENT, JUDGE))

  def test_prices(self):
    self.assertEqual(PRICES[LUNA], (0.10, 0.50))
    self.assertEqual(PRICES[JUDGE], (1.00, 5.00))

  def test_a_model_served_here_is_free_and_an_unknown_one_has_no_price(self):
    self.assertEqual(price(AGENT), (0.0, 0.0))
    self.assertEqual(price(JUDGE), (1.00, 5.00))
    self.assertIsNone(price("gpt-unknown"))


class RequestTest(unittest.TestCase):
  def sent(self, model):
    """The body the real openai client would put on the wire."""
    import httpx
    import openai
    bodies = []
    self.requests = []

    def answer(request):
      self.requests.append(request)
      bodies.append(json.loads(request.content))
      return httpx.Response(200, json={
        "id": "x", "object": "chat.completion", "created": 0, "model": model,
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": "ok"}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1,
                  "total_tokens": 2}})
    real = openai.OpenAI
    with mock.patch.object(gpt_structure, "OPENAI_API_KEY", "secret"), \
        mock.patch.object(gpt_structure.openai, "OpenAI", lambda **k: real(
          **k, http_client=httpx.Client(
            transport=httpx.MockTransport(answer)))):
      self.assertEqual(gpt_structure.gpt_request("hi", model=model), "ok")
    return bodies[0]

  def test_gpt_6_is_bounded_and_does_not_reason(self):
    for model in (LUNA, JUDGE):
      with self.subTest(model):
        self.assertEqual(self.sent(model), {
          "model": model, "messages": [{"role": "user", "content": "hi"}],
          "max_completion_tokens": 1500, "reasoning_effort": "none"})

  def test_other_reasoning_models_keep_their_own_effort_and_limit(self):
    self.assertEqual(set(self.sent("o3")), {"model", "messages"})

  def test_a_model_with_a_slash_goes_to_vllm_without_the_openai_key(self):
    with mock.patch.dict("os.environ", {}, clear=False) as env:
      env.pop("VLLM_BASE_URL", None)
      body = self.sent(AGENT)
    self.assertEqual(body, {
      "model": AGENT, "messages": [{"role": "user", "content": "hi"}],
      "max_tokens": 1500, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
      "repetition_penalty": 1.05})
    request = self.requests[0]
    self.assertEqual(str(request.url),
                     "http://127.0.0.1:6580/v1/chat/completions")
    self.assertNotIn("secret", str(request.headers.raw))

  def test_the_vllm_address_can_be_changed(self):
    with mock.patch.dict("os.environ", VLLM_BASE_URL="http://box:9/v1"):
      self.sent(AGENT)
    self.assertEqual(self.requests[0].url.host, "box")

  def test_openai_models_keep_going_to_openai(self):
    with mock.patch.dict("os.environ", VLLM_BASE_URL="http://box:9/v1"):
      self.sent(JUDGE)
    self.assertEqual(self.requests[0].url.host, "api.openai.com")
    self.assertIn("secret", self.requests[0].headers["authorization"])

  def test_gpt_4_request_is_unchanged(self):
    body = self.sent("gpt-4o")
    self.assertEqual((body["max_tokens"], body["temperature"]), (1500, 0.7))
    self.assertNotIn("reasoning_effort", body)


class MeterTest(unittest.TestCase):
  def test_reserves_the_output_limit_of_gpt_6_calls(self):
    meter, held = Meter(1), []

    def create(*args, **kwargs):
      held.append(meter.held)
      return types.SimpleNamespace(usage=types.SimpleNamespace(
        prompt_tokens=1000, completion_tokens=100))
    meter.wrap(create)(None, model=JUDGE, messages=["hi"],
                       extra_body={"max_completion_tokens": 1000})
    self.assertGreater(held[0], 0.005)
    self.assertAlmostEqual(meter.spent, 0.0015)

  def test_gpt_6_call_without_a_limit_is_refused(self):
    with self.assertRaises(OverLimit):
      Meter(1).wrap(None)(None, model=JUDGE, messages=["hi"],
                          extra_body={"reasoning_effort": "none"})

  def test_a_model_served_here_costs_nothing(self):
    meter = Meter(0)
    meter.wrap(lambda *a, **k: types.SimpleNamespace(
      usage=types.SimpleNamespace(prompt_tokens=5000, completion_tokens=100)))(
        None, model=AGENT, messages=["hi"], max_tokens=1500)
    self.assertEqual(meter.spent, 0)


class CommandTest(unittest.TestCase):
  """The commands check the server before any paid call is made."""

  def serve(self, *models):
    server = HTTPServer(("127.0.0.1", 0), type("Models", (
      BaseHTTPRequestHandler,), {
        "do_GET": lambda h: (h.send_response(200), h.send_header(
          "Content-Type", "application/json"), h.end_headers(), h.wfile.write(
            json.dumps({"object": "list", "data": [
              {"id": m, "object": "model", "created": 0, "owned_by": "vllm"}
              for m in models]}).encode())),
        "log_message": lambda *a: None}))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    self.addCleanup(server.server_close)
    self.addCleanup(server.shutdown)
    return f"http://127.0.0.1:{server.server_port}/v1"

  def check(self, url, model=AGENT):
    with mock.patch.dict("os.environ", VLLM_BASE_URL=url):
      cli.check_agent(model)

  def test_a_served_model_passes(self):
    self.check(self.serve(AGENT))

  def test_another_model_or_no_server_stops_the_command(self):
    with self.assertRaisesRegex(SystemExit, "serves other/model"):
      self.check(self.serve("other/model"))
    with self.assertRaisesRegex(SystemExit, "vllm serve " + AGENT):
      self.check("http://127.0.0.1:9/v1")

  def test_an_openai_agent_needs_no_server(self):
    self.check("http://127.0.0.1:9/v1", "gpt-4o-mini")

  def test_compare_takes_an_agent_model_and_checks_it_first(self):
    with tempfile.TemporaryDirectory() as d:
      (Path(d) / "q.json").write_text("[]")
      argv = ["benchmark", "compare", "--person", "ann", "--page", "a=a.md",
              "--questions", f"{d}/q.json", "--out", f"{d}/out",
              "--max-usd", "1", "--model", "gpt-4o-mini"]
      order = []
      with mock.patch("sys.argv", argv), \
          mock.patch.object(cli, "check_agent",
                            lambda m: order.append(("check", m))), \
          mock.patch.object(compare, "compare", lambda *a, **k: order.append(
            ("compare", k["model"]))), \
          redirect_stdout(io.StringIO()):
        cli.main()
    self.assertEqual(order, [("check", "gpt-4o-mini"),
                             ("compare", "gpt-4o-mini")])

  def test_coverage_only_asks_no_agent_so_needs_no_server(self):
    with tempfile.TemporaryDirectory() as d:
      (Path(d) / "q.json").write_text("[]")
      argv = ["benchmark", "compare", "--person", "ann", "--page", "a=a.md",
              "--questions", f"{d}/q.json", "--out", f"{d}/out",
              "--max-usd", "1", "--coverage-only"]
      with mock.patch("sys.argv", argv), \
          mock.patch.dict("os.environ", VLLM_BASE_URL="http://127.0.0.1:9/v1"), \
          mock.patch.object(compare, "compare", lambda *a, **k: {}), \
          redirect_stdout(io.StringIO()):
        cli.main()

  def test_the_default_run_folder_is_one_folder(self):
    self.assertEqual(cli.run_folder("round26", "open", AGENT).name,
                     "round26-open-mlx-community-Qwen2-7B-Instruct-4bit")
    self.assertEqual(cli.run_folder("round26", "open", AGENT).parent, cli.RUNS)


if __name__ == "__main__":
  unittest.main()
