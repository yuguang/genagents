"""Offline tests for the HippoRAG retriever: a local stub service, no model calls."""
import contextlib
import io
import json
import os
import socket
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from genagents.genagents import GenerativeAgent
from genagents.modules import profile_qa as pq
from simulation_engine import gpt_structure
from simulation_engine.settings import LLM_PROMPT_DIR

LOGGER = "genagents.modules.profile_qa"


class Stub:
  """A local HTTP server. `reply` is (status, body) or a function of the handler."""

  def __init__(self, test, reply=(200, {})):
    self.reply, self.requests, self.release = reply, [], threading.Event()
    stub = self

    class Handler(BaseHTTPRequestHandler):
      def log_message(self, *args):
        pass

      def serve(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        stub.requests.append({"method": self.command, "path": self.path,
                              "auth": self.headers.get("Authorization"),
                              "body": json.loads(body) if body else None})
        if callable(stub.reply):
          return stub.reply(self)
        stub.send(self, *stub.reply)

      do_GET = do_PUT = do_POST = serve

    self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    self.server.daemon_threads = True
    self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
    threading.Thread(target=self.server.serve_forever, args=(0.01,),
                     daemon=True).start()
    test.addCleanup(self.close)

  @staticmethod
  def send(handler, status, body, headers=()):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    handler.send_response(status)
    for name, value in headers:
      handler.send_header(name, value)
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)

  def stall(self, handler):
    """Sends the headers, then nothing."""
    handler.send_response(200)
    handler.send_header("Content-Length", "100")
    handler.end_headers()
    handler.wfile.flush()
    self.release.wait(10)

  def trickle(self, handler):
    """Never finishes the headers, but never goes quiet either."""
    try:
      handler.wfile.write(b"HTTP/1.1 200 OK\r\nX-Slow: ")
      for _ in range(200):  # ends after ~4 s, so an unbounded call fails
        if self.release.wait(0.02):
          break
        handler.wfile.write(b".")
        handler.wfile.flush()
    except OSError:
      pass

  def close(self):
    self.release.set()
    self.server.shutdown()
    self.server.server_close()


def closed_url():
  with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    return f"http://127.0.0.1:{sock.getsockname()[1]}"


def passages(*texts):
  return {"passages": [{"ids": [str(i)], "text": t, "rank": i + 1, "metadata": {}}
                       for i, t in enumerate(texts)],
          "mode": "graph", "version": 1}


class Client(unittest.TestCase):
  def test_requests_match_the_service(self):
    """protects=methods, paths, bodies and bearer header the service defines;
    fails_when=a path, method, field or header differs;
    no_claim=that the real service accepts them."""
    stub = Stub(self, (200, {"state": "ready"}))
    client = pq.ProfileQAClient(stub.url + "/", token="t0ken")
    client.status("genagents", "ada")
    client.sync("genagents", "ada", [{"id": "0", "text": "x", "metadata": {}}])
    stub.reply = (200, passages("x"))
    self.assertEqual(client.evidence("genagents", "ada", "q?", 7), passages("x"))
    self.assertEqual(
      [(r["method"], r["path"], r["body"]) for r in stub.requests],
      [("GET", "/v1/genagents/ada", None),
       ("PUT", "/v1/genagents/ada",
        {"documents": [{"id": "0", "text": "x", "metadata": {}}]}),
       ("POST", "/v1/genagents/ada/evidence", {"question": "q?", "top_k": 7})])
    self.assertEqual({r["auth"] for r in stub.requests}, {"Bearer t0ken"})

  def test_bad_replies_are_one_error_type(self):
    """protects=callers only ever handle ProfileQAError;
    fails_when=bad JSON, a wrong shape or a dropped connection escapes as something else;
    no_claim=every malformed reply a server could send."""
    stub = Stub(self)
    client = pq.ProfileQAClient(stub.url)
    for body in (b"not json", b"\xff", b"[]", {}, {"passages": "x"},
                 {"passages": [{"ids": ["1"], "rank": 1}]},
                 {"passages": [{"ids": ["1"], "text": "x", "rank": "1"}]}):
      stub.reply = (200, body)
      with self.subTest(body=body), self.assertRaises(pq.ProfileQAError):
        client.evidence("genagents", "ada", "q", 1)
    stub.reply = lambda handler: handler.connection.shutdown(socket.SHUT_RDWR)
    with self.assertRaises(pq.ProfileQAError):
      client.status("genagents", "ada")
    stub.reply = (200, {"state": 3})
    with self.assertRaises(pq.ProfileQAError):
      client.status("genagents", "ada")

  def test_timeout_bounds_the_whole_call(self):
    """protects=a slow server cannot hold up a chat turn past the timeout;
    fails_when=a stall after the headers, or headers trickled within the socket
    timeout, keeps the call waiting;
    no_claim=that the abandoned connection is closed when the call returns."""
    stub = Stub(self)
    client = pq.ProfileQAClient(stub.url, timeout=0.2)
    for reply in (stub.stall, stub.trickle):
      stub.reply = reply
      started = time.monotonic()
      with self.assertRaisesRegex(pq.ProfileQAError, "timed out"):
        client.status("genagents", "ada")
      self.assertLess(time.monotonic() - started, 2)

  def test_redirect_is_not_followed(self):
    """protects=the token stays with the configured host;
    fails_when=a redirect sends any request to another server;
    no_claim=anything about proxies between the two."""
    other = Stub(self, (200, {"state": "ready"}))
    stub = Stub(self)
    client = pq.ProfileQAClient(stub.url, token="t0ken")
    for code in (301, 302, 303, 307, 308):
      stub.reply = lambda h: Stub.send(h, code, b"", [("Location", other.url + h.path)])
      with self.subTest(code=code), self.assertRaises(pq.ProfileQAError):
        client.status("genagents", "ada")
    self.assertEqual(other.requests, [])

  def test_loopback_ignores_proxy_variables(self):
    """protects=a local service is reached directly, whatever proxy is configured;
    fails_when=HTTP_PROXY diverts a loopback request;
    no_claim=proxy handling for other hosts."""
    stub = Stub(self, (200, {"state": "ready"}))
    proxy = closed_url()
    with mock.patch.dict(os.environ, {"http_proxy": proxy, "HTTP_PROXY": proxy,
                                      "no_proxy": "", "NO_PROXY": ""}):
      self.assertEqual(pq.ProfileQAClient(stub.url).status("genagents", "ada"),
                       {"state": "ready"})

  def test_token_is_not_in_errors(self):
    """protects=the token is never printed with a failure;
    fails_when=an error message or its chained cause quotes the token;
    no_claim=what a debugger or http.client debug output shows."""
    stub = Stub(self, (401, {"detail": {"code": "s3cret", "message": "s3cret"}}))
    for url, token in ((stub.url, "s3cret"), (stub.url, "s3cret\nX: 1"),
                       ("not-a-url", "s3cret"), ("file:///etc/hosts", "s3cret")):
      with self.subTest(url=url, token=token):
        with self.assertRaises(pq.ProfileQAError) as raised:
          pq.ProfileQAClient(url, token=token).status("genagents", "ada")
        self.assertNotIn("s3cret", str(raised.exception))
        self.assertIsNone(raised.exception.__cause__)
        self.assertIsNone(raised.exception.__context__)


DIALOGUE = [("Interviewer", "Where did you grow up?"), ("Ada Byron", "In London."),
            ("Interviewer", "What did you study?")]
STR_DIALOGUE = ("[Interviewer]: Where did you grow up?\n[Ada Byron]: In London.\n"
                "[Interviewer]: What did you study?\n[Ada Byron]: [Fill in]\n")
QUESTION = "Where did you grow up?\nWhat did you study?"


def expected_prompt(memories):
  """The prompt the code before this change sent for these memories, in this order."""
  desc = ("Self description: {'first_name': 'Ada', 'last_name': 'Byron'}\n==\n"
          "Other observations about the subject:\n\n"
          + "".join(f"{m}\n" for m in memories))
  return gpt_structure.generate_prompt(
    [desc, "A chat.", STR_DIALOGUE],
    f"{LLM_PROMPT_DIR}/generative_agent/interaction/utternace/utterance_v1.txt")


# What the stream gives for 121 memories: the least relevant one, 050, is left out.
STREAMED = [f"memory {i:03}" for i in range(121) if i != 50]


class AgentCase(unittest.TestCase):
  def setUp(self):
    self.prompts, self.anchors = [], []
    temp = tempfile.TemporaryDirectory()
    self.addCleanup(temp.cleanup)
    self.root = Path(temp.name)

    def model(prompt, model="", max_tokens=0):
      self.prompts.append(prompt)
      if "Option:" in prompt:
        return '{"1": {"Reasoning": "r", "Response": "Yes"}}'
      if "Range:" in prompt:
        return '{"1": {"Reasoning": "r", "Response": 3}}'
      return '{"utterance": "Mathematics."}'

    def embed(text):
      self.anchors.append(text)
      return [1.0, 0.0]

    for patcher in (
        mock.patch.object(gpt_structure, "gpt_request", model),
        mock.patch("genagents.modules.memory_stream.get_text_embedding", embed),
        mock.patch("genagents.modules.memory_stream.generate_importance_score",
                   lambda records: [50]),
        mock.patch.dict(os.environ)):
      patcher.start()
      self.addCleanup(patcher.stop)
    for name in ("HIPPORAG_URL", "HIPPORAG_PROFILES_TOKEN"):
      os.environ.pop(name, None)

  def folder(self, count, name="Ada-Byron"):
    path = self.root / str(count) / name
    (path / "memory_stream").mkdir(parents=True)
    nodes = [{"node_id": i, "node_type": "observation", "content": f"memory {i:03}",
              "importance": 50, "created": i, "last_retrieved": i,
              "pointer_id": None} for i in range(count)]
    embeddings = {f"memory {i:03}": [0.0, 1.0] if i == 50 else [1.0, i / 1000]
                  for i in range(count)}
    (path / "scratch.json").write_text(
      json.dumps({"first_name": "Ada", "last_name": "Byron"}))
    (path / "memory_stream" / "nodes.json").write_text(json.dumps(nodes))
    (path / "memory_stream" / "embeddings.json").write_text(json.dumps(embeddings))
    return str(path)

  def agent(self, url=None, count=121, **kwargs):
    if url:
      os.environ["HIPPORAG_URL"] = url
    return GenerativeAgent(self.folder(count, **kwargs))

  def ask(self, agent, dialogue=DIALOGUE):
    self.assertEqual(agent.utterance(dialogue, "A chat."), "Mathematics.")
    return self.prompts[-1]

  def failures(self):
    """The service failures of criteria 3 and 4, as (name, url)."""
    stalled = Stub(self)
    stalled.reply = stalled.stall
    return [("refused", closed_url()), ("timeout", stalled.url),
            ("404", Stub(self, (404, {"detail": {"code": "not_indexed"}})).url),
            ("500", Stub(self, (500, b"oops")).url)]


class Retrieval(AgentCase):
  def test_unset_url_sends_the_same_prompt_as_before(self):
    """protects=criterion 1: with HIPPORAG_URL unset the prompt is byte-identical;
    fails_when=the retrieval query, the memories, their order or the layout change;
    no_claim=real embeddings, or prompts for other dialogues."""
    for agent, memories in ((GenerativeAgent(self.folder(0)), []),
                            (self.agent(count=121), STREAMED)):
      self.assertIsInstance(agent.retriever, pq.StreamRetriever)
      self.assertEqual(self.ask(agent).encode(), expected_prompt(memories).encode())
    self.assertEqual(self.anchors, [STR_DIALOGUE])
    blank = GenerativeAgent()
    blank.scratch = {"first_name": "Ada", "last_name": "Byron"}
    self.assertEqual(self.ask(blank), expected_prompt([]))

  def test_service_passages_replace_the_memories_in_rank_order(self):
    """protects=criterion 2: exactly the returned passages, in rank order;
    fails_when=a memory is added or dropped, order follows the array instead of
    rank, or the question, profile or token differ from the issue;
    no_claim=that the service ranks well."""
    reply = passages("born in London", "studied mathematics", "met Babbage")
    reply["passages"].reverse()
    stub = Stub(self, (200, reply))
    os.environ["HIPPORAG_PROFILES_TOKEN"] = "t0ken"
    agent = self.agent(stub.url + "/")
    self.assertEqual(self.ask(agent), expected_prompt(
      ["born in London", "studied mathematics", "met Babbage"]))
    self.assertEqual(stub.requests, [{
      "method": "POST", "path": "/v1/genagents/ada-byron/evidence",
      "auth": "Bearer t0ken", "body": {"question": QUESTION, "top_k": 10}}])
    self.assertEqual(self.anchors, [])

  def test_each_failure_falls_back_with_one_warning(self):
    """protects=criterion 3: a failing service leaves the chat as before;
    fails_when=a refusal, timeout, 404, 500 or empty reply raises, changes the
    prompt, or logs other than one warning;
    no_claim=that 5 s is short enough for a person waiting."""
    empty = ("empty", Stub(self, (200, passages())).url)
    for name, url in self.failures() + [empty]:
      with self.subTest(name):
        os.environ["HIPPORAG_URL"] = url
        agent = GenerativeAgent(self.folder(121, name=f"a-{name}"))
        agent.retriever.client.timeout = 0.2
        with self.assertLogs(LOGGER, "WARNING") as logs:
          self.assertEqual(self.ask(agent), expected_prompt(STREAMED))
        self.assertEqual(len(logs.records), 1)

  def test_without_fallback_each_failure_raises(self):
    """protects=criterion 4: the benchmark cannot record a failure as a result;
    fails_when=any failure returns memories instead of raising ProfileQAError;
    no_claim=anything about the benchmark's own handling of the error."""
    agent = self.agent(count=121)
    for name, url in self.failures() + [("empty", Stub(self, (200, passages())).url)]:
      agent.retriever = pq.HippoRAGRetriever(
        pq.ProfileQAClient(url, timeout=0.2), "genagents", "ada")
      with self.subTest(name), self.assertRaises(pq.ProfileQAError):
        agent.utterance(DIALOGUE)
    self.assertEqual(self.prompts, [])

  def test_small_streams_make_no_request(self):
    """protects=criterion 5: 120 or fewer memories, counted at each turn, stay local;
    fails_when=a request is made at 120, or none once a 121st memory is added;
    no_claim=direct HippoRAGRetriever use, which always asks the service."""
    stub = Stub(self, (200, passages("from the service")))
    agent = self.agent(stub.url, count=120)
    self.assertEqual(self.ask(agent),
                     expected_prompt([f"memory {i:03}" for i in range(120)]))
    self.assertEqual(stub.requests, [])
    agent.remember("memory 120")
    self.assertEqual(self.ask(agent), expected_prompt(["from the service"]))
    self.assertEqual(len(stub.requests), 1)

    agent.memory_stream = GenerativeAgent().memory_stream
    agent.retriever = pq.HippoRAGRetriever(agent.retriever.client, "genagents", "ada")
    self.ask(agent)
    self.assertEqual(len(stub.requests), 2)

  def test_survey_answers_never_call_the_service(self):
    """protects=criterion 6: categorical and numerical answers are unchanged;
    fails_when=either sends a request;
    no_claim=the other prompt builders in interaction.py."""
    stub = Stub(self, (200, passages("from the service")))
    agent = self.agent(stub.url)
    agent.categorical_resp({"Tea?": ["Yes", "No"]})
    agent.numerical_resp({"How much?": [1, 5]})
    self.assertEqual(stub.requests, [])
    self.assertEqual(len(self.prompts), 2)
    self.assertTrue(all("memory 120" in p for p in self.prompts))

  def test_question_is_the_interviewers_last_turns(self):
    """protects=what the service is asked;
    fails_when=agent turns are sent, more than two turns, over 4000 characters
    (the service rejects them), or a request with no interviewer turn;
    no_claim=that two turns are the best query."""
    stub = Stub(self, (200, passages("p")))
    retriever = pq.HippoRAGRetriever(pq.ProfileQAClient(stub.url), "genagents", "ada")
    agent = self.agent(count=121)
    rows = [("Jane", "one"), ("Ada Byron", "mine"), ("Jane", "two"), ("Sam", "three")]
    for dialogue, question in ((rows, "two\nthree"), (rows[:2], "one"),
                               ([("Jane", "x" * 5000 + "end")], "x" * 3997 + "end")):
      retriever.retrieve(agent, dialogue, "anchor")
      self.assertEqual(stub.requests[-1]["body"]["question"], question)
    for dialogue in ([], [("Ada Byron", "mine")], [("Jane", "  ")]):
      with self.assertRaises(pq.ProfileQAError):
        retriever.retrieve(agent, dialogue, "anchor")
    self.assertEqual(len(stub.requests), 3)

  def test_folder_name_is_the_profile_id(self):
    """protects=the index is named after the folder, not the random agent id;
    fails_when=case or a trailing slash changes the name, or a name the service
    rejects breaks loading instead of keeping the stream with one warning;
    no_claim=that two folders with one name hold the same memories."""
    os.environ["HIPPORAG_URL"] = closed_url()
    agent = GenerativeAgent(self.folder(121) + "/")
    self.assertEqual((agent.retriever.namespace, agent.retriever.profile_id),
                     ("genagents", "ada-byron"))
    with self.assertLogs(LOGGER, "WARNING") as logs:
      agent = GenerativeAgent(self.folder(1, name="Ada Byron"))
    self.assertEqual(len(logs.records), 1)
    self.assertIsInstance(agent.retriever, pq.StreamRetriever)


class Sync(AgentCase):
  def run_sync(self, *argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
      code = pq.main(["sync", *argv])
    return code, out.getvalue()

  def service(self, *states, url=True):
    """A stub that answers the PUT and each poll with the next state."""
    stub, left = Stub(self), list(states)

    def reply(handler):
      state = left.pop(0) if len(left) > 1 else left[0]
      Stub.send(handler, 202 if handler.command == "PUT" else 200,
                {"state": state, "error": "boom" if state == "failed" else None})

    stub.reply = reply
    if url:
      os.environ["HIPPORAG_URL"] = stub.url
    return stub

  def test_without_yes_nothing_is_sent(self):
    """protects=criterion 7: memories leave the machine only after consent;
    fails_when=any request, even a GET, is made without --yes;
    no_claim=that a person reads the notice."""
    stub = self.service("ready")
    code, out = self.run_sync(self.folder(2))
    self.assertEqual((code, stub.requests), (1, []))
    self.assertIn("model provider", out)
    self.assertIn("--yes", out)

  def test_sends_every_memory_and_waits_for_the_build(self):
    """protects=the index holds each non-empty memory under its node_id;
    fails_when=a memory is missing, an id is not text, an empty one is sent, or
    the command returns before the build ends;
    no_claim=that the real build succeeds."""
    stub = self.service("building", "building", "ready")
    folder = self.folder(4)
    nodes = Path(folder, "memory_stream", "nodes.json")
    data = json.loads(nodes.read_text())
    data[1]["content"], data[2]["content"] = "", "  "
    nodes.write_text(json.dumps(data))
    with mock.patch.object(pq, "POLL_SECONDS", 0.01):
      code, out = self.run_sync(folder, "--yes")
    self.assertEqual(code, 0)
    self.assertEqual([r["method"] for r in stub.requests], ["PUT", "GET", "GET"])
    self.assertEqual(stub.requests[0]["path"], "/v1/genagents/ada-byron")
    self.assertEqual(stub.requests[0]["body"], {"documents": [
      {"id": "0", "text": "memory 000", "metadata": {}},
      {"id": "3", "text": "memory 003", "metadata": {}}]})
    self.assertIn("Skipped 2", out)
    self.assertIn('"state": "ready"', out)

  def test_a_build_that_fails_or_never_ends_exits_non_zero(self):
    """protects=scripts can tell the index is not usable;
    fails_when=a failed, unfinished or refused build exits zero or polls forever;
    no_claim=the real 60-minute wait; the limit is shortened here."""
    with mock.patch.object(pq, "POLL_SECONDS", 0.01), \
         mock.patch.object(pq, "SYNC_LIMIT_SECONDS", 0.05):
      for name, states, text in (("failed", ("building", "failed"), "boom"),
                                 ("endless", ("building",), "still building")):
        self.service(*states)
        with self.subTest(name):
          code, out = self.run_sync(self.folder(1, name=name), "--yes")
          self.assertEqual(code, 1)
          self.assertIn(text, out)
      os.environ["HIPPORAG_URL"] = closed_url()
      code, out = self.run_sync(self.folder(1), "--yes")
      self.assertEqual(code, 1)
      self.assertIn("refused", out)

  def test_nothing_is_sent_when_it_cannot_be_right(self):
    """protects=no request without a URL, a usable name or a usable memory;
    fails_when=a request is made (an empty list would delete the profile) or the
    reason is not stated;
    no_claim=other damage to an agent folder."""
    stub = self.service("ready", url=False)
    for name, argv, url, text in (
        ("no url", self.folder(1), None, "HIPPORAG_URL is not set"),
        ("bad name", self.folder(2, name="Ada Byron"), stub.url, "profile id"),
        ("no memories", self.folder(0), stub.url, "no memories"),
        ("no folder", str(self.root / "gone"), stub.url, "nodes.json")):
      if url:
        os.environ["HIPPORAG_URL"] = url
      with self.subTest(name):
        code, out = self.run_sync(argv, "--yes")
        self.assertEqual(code, 1)
        self.assertIn(text, out)
    self.assertEqual(stub.requests, [])


if __name__ == "__main__":
  unittest.main()
