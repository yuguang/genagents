"""The models the benchmark uses and how they are called."""
import inspect
import io
import json
import types
import unittest
from contextlib import redirect_stdout
from unittest import mock

from tests import test_benchmark  # noqa: F401  (stubs settings if missing)
from benchmark import __main__ as cli
from benchmark import compare, estimate, retrieval
from benchmark.meter import PRICES, Meter, OverLimit
from simulation_engine import gpt_structure

AGENT, JUDGE, LUNA = "gpt-4o-mini", "gpt-6.1-terra", "gpt-6-luna"


class DefaultsTest(unittest.TestCase):
  def test_page_comparisons_use_4o_mini_agents_and_a_terra_judge(self):
    for function in (compare.compare, retrieval.compare_retrieval,
                     estimate.estimate):
      with self.subTest(function.__name__):
        given = inspect.signature(function).parameters
        self.assertEqual((given["model"].default, given["judge_model"].default),
                         (AGENT, JUDGE))

  def test_run_command_uses_4o_mini_agents_and_a_terra_judge(self):
    with mock.patch.object(cli, "cmd_run") as ran, \
        mock.patch("sys.argv", ["benchmark", "run"]), \
        redirect_stdout(io.StringIO()):
      cli.main()
    args = ran.call_args.args[0]
    self.assertEqual((args.model, args.judge_model), (AGENT, JUDGE))

  def test_prices(self):
    self.assertEqual(PRICES[LUNA], (0.10, 0.50))
    self.assertEqual(PRICES[JUDGE], (1.00, 5.00))


class RequestTest(unittest.TestCase):
  def sent(self, model):
    """The body the real openai client would put on the wire."""
    import httpx
    import openai
    bodies = []

    def answer(request):
      bodies.append(json.loads(request.content))
      return httpx.Response(200, json={
        "id": "x", "object": "chat.completion", "created": 0, "model": model,
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": "ok"}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1,
                  "total_tokens": 2}})
    client = openai.OpenAI(api_key="none", http_client=httpx.Client(
      transport=httpx.MockTransport(answer)))
    with mock.patch.object(gpt_structure.openai, "OpenAI", lambda **k: client):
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


if __name__ == "__main__":
  unittest.main()
