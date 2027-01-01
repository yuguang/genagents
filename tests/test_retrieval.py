import contextlib
import hashlib
import io
import json
import os
import re
import socket
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from benchmark import __main__ as cli
from benchmark import compare as c
from benchmark import estimate
from benchmark import retrieval as r
from genagents.modules import memory_stream
from simulation_engine import gpt_structure


def vector(text):
  """A fixed pseudo-random embedding, so rankings repeat from run to run."""
  return [b - 127.5 for b in hashlib.sha256(text.encode()).digest()]


class Models:
  """Stands in for every model call, and keeps what each was asked."""

  def __init__(self):
    self.prompts, self.embedded = [], []

  def agent(self, prompt, model="", max_tokens=1500):
    self.prompts.append(prompt)
    return json.dumps({"utterance": "RIGHT" if "said thing 7." in prompt
                       else "WRONG"})

  def benchmark(self, prompt, model="", max_tokens=1500):
    self.prompts.append(prompt)
    if "Numbered statements" in prompt:
      return json.dumps({"view": "v007" if "said thing 7." in prompt else "none"})
    return json.dumps({"verdict": "right" if "RIGHT\n<End of answer>" in prompt
                       else "wrong"})

  def one(self, text, *a, **k):
    self.embedded.append(text)
    return vector(text)

  def many(self, texts, *a, **k):
    self.embedded += texts
    return [vector(t) for t in texts]

  @contextlib.contextmanager
  def patched(self):
    with mock.patch.object(gpt_structure, "gpt_request", self.agent), \
        mock.patch.object(c.llm, "gpt_request", self.benchmark), \
        mock.patch.object(memory_stream, "get_text_embedding", self.one), \
        mock.patch.object(c.llm, "get_text_embeddings", self.many):
      yield self


def page(count, changed=""):
  """An invented person's page of `count` views, all citing one of two texts."""
  views = "\n\n".join(
    f"v{i:03}. In 2020, Example said thing {i}.{changed}[s0{1 + i % 2}]"
    for i in range(1, count + 1))
  return ("# Ann Example\n\n## Introduction\n\nEngineer.\n\n## Views\n\n"
          f"{views}\n\n## Sources\n\ns01. [One](https://a.org/1), post, 1 May "
          "2020.\n\ns02. [Two](https://a.org/2), post, 1 May 2021.\n")


QUESTIONS = [
  {"id": "q1", "question": "What did Ann Example say seventh?", "truth": "T1",
   "url": "https://a.org/2"},
  {"id": "q2", "question": "What did Ann Example say elsewhere?", "truth": "T2",
   "url": "https://a.org/9"}]

# What `compare` wrote for `_old_run` before --retrieval-arms existed.
OLD_CONFIG = """{
  "slug": "ann",
  "model": "gpt-4o-mini",
  "judge_model": "gpt-4o",
  "grades": 3,
  "questions": "@QUESTIONS@",
  "pages": {
    "base": "@BASE@",
    "new": "@NEW@"
  }
}"""

# Its report.json, with the same placeholders.
OLD_REPORT = """{
  "baseline": "base",
  "config": {
    "slug": "ann",
    "model": "gpt-4o-mini",
    "judge_model": "gpt-4o",
    "grades": 3,
    "questions": "@QUESTIONS@",
    "pages": {
      "base": "@BASE@",
      "new": "@NEW@"
    }
  },
  "coverage": {
    "base": 1,
    "new": 1
  },
  "coverage_vs_baseline": {
    "new": {
      "n": 2,
      "texts": 2,
      "baseline": 50.0,
      "other": 50.0,
      "gain": 0.0,
      "low": 0.0,
      "high": 0.0,
      "wins": 0,
      "losses": 0,
      "p": 1.0
    }
  },
  "accuracy": {
    "new": {
      "n": 2,
      "texts": 2,
      "baseline": 100.0,
      "other": 100.0,
      "gain": 0.0,
      "low": 0.0,
      "high": 0.0,
      "wins": 0,
      "losses": 0,
      "p": 1.0
    },
    "name": {
      "n": 2,
      "texts": 2,
      "baseline": 100.0,
      "other": 0.0,
      "gain": -100.0,
      "low": -100.0,
      "high": -100.0,
      "wins": 0,
      "losses": 2,
      "p": 0.5
    }
  },
  "usd": 0.0
}"""


class ExistingCompareTest(unittest.TestCase):
  def setUp(self):
    folder = tempfile.TemporaryDirectory()
    self.addCleanup(folder.cleanup)
    self.d = Path(folder.name)
    (self.d / "a.md").write_text(page(8))
    (self.d / "b.md").write_text(page(8, " Indeed."))
    self.pages = {"base": str(self.d / "a.md"), "new": str(self.d / "b.md")}

  def _old_run(self, models):
    with models.patched():
      return c.compare(self.pages, "ann", QUESTIONS, self.d / "out", self.d,
                       limit_usd=1, name_arm=True, grades=3, threads=1,
                       model="gpt-4o-mini", judge_model="gpt-4o")

  def _digest(self, models):
    """One hash over every prompt and every line of the logs."""
    lines = sorted(models.prompts)
    for name in ("coverage", "answers", "grades"):
      lines += sorted((self.d / "out" / f"{name}.jsonl").read_text().splitlines())
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()

  def test_outputs_are_as_before(self):
    """protects=config.json, report.json, prompts and logs of compare without the
    flag; fails_when=any of them differs by a byte; no_claim=real model replies,
    or the order of log lines written by several threads."""
    models = Models()
    self._old_run(models)
    out = self.d / "out"
    self.assertEqual((out / "config.json").read_text(), self._filled(OLD_CONFIG))
    self.assertEqual((out / "report.json").read_text(),
                     self._filled(OLD_REPORT))
    self.assertEqual(self._digest(models), "f2dd38a409f05c7e488aa77d6834d8983"
                     "d792ad3522c83227ce77b980bacc423")

  def test_a_folder_from_before_resumes_without_a_call(self):
    """protects=resuming a run folder written before the flag existed;
    fails_when=its config is refused or any logged call is made again;
    no_claim=folders from versions older than the current config keys."""
    out = self.d / "out"
    out.mkdir()
    (out / "config.json").write_text(self._filled(OLD_CONFIG))
    keys = [(q, p) for q in ("q1", "q2") for p in ("base", "new")]
    arms = [(q, a) for q in ("q1", "q2") for a in ("base", "new", "name")]
    log = lambda name, rows: (out / name).write_text(
      "".join(json.dumps(row) + "\n" for row in rows))
    log("coverage.jsonl", [[list(k), "v007" if k[0] == "q1" else "none"]
                           for k in keys])
    log("answers.jsonl", [[list(k), "x"] for k in arms])
    log("grades.jsonl", [[[q, a, k], "wrong" if a == "name" else "right"]
                         for q, a in arms for k in range(3)])
    models = Models()
    self._old_run(models)
    self.assertEqual(models.prompts, [])
    self.assertEqual((out / "report.json").read_text(),
                     self._filled(OLD_REPORT))

  def _filled(self, template):
    sha = lambda name: hashlib.sha256((self.d / name).read_bytes()).hexdigest()
    questions = hashlib.sha256(
      json.dumps(QUESTIONS, sort_keys=True).encode()).hexdigest()
    return (template.replace("@QUESTIONS@", questions)
            .replace("@BASE@", sha("a.md")).replace("@NEW@", sha("b.md")))


class SeeingModels(Models):
  """The answer lists the views the prompt held, in order; view 7 is right."""

  def __init__(self):
    super().__init__()
    self.answered = self.judged = 0
    self.stop_answers_at = self.stop_grades_at = None

  def agent(self, prompt, model="", max_tokens=1500):
    if self.answered == self.stop_answers_at:
      raise Killed()
    self.prompts.append(prompt)
    self.answered += 1
    seen = re.findall(r"^In 2020, Example said thing (\d+)\.$", prompt, re.M)
    return json.dumps({"utterance": f"saw {','.join(seen)} "
                       f"{'RIGHT' if '7' in seen else 'WRONG'}"})

  def benchmark(self, prompt, model="", max_tokens=1500):
    if "Numbered statements" not in prompt:
      if self.judged == self.stop_grades_at:
        raise Killed()
      self.judged += 1
    return super().benchmark(prompt, model)


class Killed(BaseException):
  """Stands for the process being stopped."""


class Service:
  """A stand-in for the profile service, on localhost."""

  def __init__(self):
    self.requests, self.documents, self.state = [], {}, "ready"
    self.count, self.version, self.failure, self.delay = None, 1, None, 0.0
    self.picked = ["v007", "v003", "v128", "v050", "v051", "v052", "v053",
                   "v054", "v055", "v002"]     # in rank order
    self.mode = lambda question: "graph"
    self.passages = self.from_page

  def from_page(self, question):
    return [{"ids": [i], "text": self.documents[i], "rank": n, "metadata": {}}
            for n, i in enumerate(self.picked, 1)]

  def status(self):
    count = len(self.documents) if self.count is None else self.count
    return {"state": self.state, "version": self.version, "documents": count,
            "digest": "d", "error": None,
            "usage": {"llm_calls": 260, "prompt_tokens": 1000000,
                      "completion_tokens": 1000000}}

  def lookups(self):
    return [body["question"] for method, path, body in self.requests
            if path.endswith("/evidence")]

  def serve(self, test):
    service = self

    class Handler(BaseHTTPRequestHandler):
      def handle_one(self):
        length = int(self.headers.get("content-length") or 0)
        body = json.loads(self.rfile.read(length)) if length else None
        service.requests.append((self.command, self.path, body))
        code = 200
        if self.command == "PUT":
          service.documents = {d["id"]: d["text"] for d in body["documents"]}
          reply = {**service.status(), "state": "building"}
        elif self.command == "GET":
          reply = service.status()
        else:
          time.sleep(service.delay)
          if service.failure and service.failure(body["question"]):
            code, reply = 502, {"detail": {"code": "model_error"}}
          else:
            reply = {"passages": service.passages(body["question"]),
                     "mode": service.mode(body["question"]),
                     "version": service.version}
        data = json.dumps(reply).encode()
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
          self.send_response(code)
          self.send_header("Content-Length", str(len(data)))
          self.end_headers()
          self.wfile.write(data)

      do_GET = do_PUT = do_POST = handle_one

      def log_message(self, *args):
        pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.01,),
                     daemon=True).start()
    test.addCleanup(server.server_close)
    test.addCleanup(server.shutdown)
    self.host = f"127.0.0.1:{server.server_port}"
    env = mock.patch.dict(os.environ, {
      "HIPPORAG_URL": f"http://{self.host}",
      "HIPPORAG_PROFILES_TOKEN": "s3cret-token"})
    env.start()
    test.addCleanup(env.stop)
    return self


class RetrievalTest(unittest.TestCase):
  def setUp(self):
    folder = tempfile.TemporaryDirectory()
    self.addCleanup(folder.cleanup)
    self.d = Path(folder.name)
    (self.d / "p.md").write_text(page(130))
    self.pages = {"new": str(self.d / "p.md")}
    self.out = self.d / "out"
    self.id = "ann-" + hashlib.sha256(page(130).encode()).hexdigest()[:12]
    self.service = Service().serve(self)
    self.service.documents = dict(re.findall(r"^(v\d+)\. (.*)\[s0\d\]$",
                                             page(130), re.M))

  def compare(self, models, questions=QUESTIONS, **kw):
    with models.patched():
      return r.compare_retrieval(
        self.pages, "ann", questions, self.out, self.d / "cache",
        **{"limit_usd": 1, "grades": 3, "threads": 1,
           "progress": lambda line: None, **kw})

  def log(self, name):
    path = self.out / f"{name}.jsonl"
    if not path.exists():
      return {}
    return {tuple(k): v for k, v in map(json.loads, path.read_text().splitlines())}

  def seen(self, question, arm):
    """The view numbers in the prompt behind a logged answer."""
    listed = self.log("answers")[question, arm].split()[1:-1]
    return [int(n) for n in "".join(listed).split(",") if n]

  def ranking(self, models, question):
    """Page order numbers, best first, by the embed arms' own query."""
    anchor = vector(next(t for t in models.embedded
                         if question["question"] in t))
    return sorted(range(1, 131), reverse=True, key=lambda i: memory_stream.cos_sim(
      vector(f"In 2020, Example said thing {i}."), anchor))

  def test_each_arm_shows_its_views(self):
    """protects=which views each arm puts in the prompt and in what order;
    fails_when=a count is off, embed-10 is not the first 10 of embed-120's
    ranking, or hipporag-10 shows other views than it looked up; no_claim=that
    real embeddings or HippoRAG choose well."""
    models = SeeingModels()
    self.compare(models)
    for question in QUESTIONS:
      q, ranked = question["id"], self.ranking(models, question)
      self.assertEqual(self.seen(q, "embed-120"), sorted(ranked[:120]))
      self.assertEqual(self.seen(q, "embed-10"), sorted(ranked[:10]))
      self.assertEqual(self.seen(q, "hipporag-10"),
                       sorted(int(i[1:]) for i in self.service.picked))
      self.assertEqual(self.seen(q, "name"), [])
    self.assertEqual(self.log("evidence")["q1",]["ids"], self.service.picked)
    self.assertEqual(self.service.lookups(), [q["question"] for q in QUESTIONS])
    self.assertEqual({m for m, _, _ in self.service.requests}, {"GET", "POST"})
    self.assertEqual(self.service.requests[1][1:], (
      f"/v1/bench/{self.id}/evidence",
      {"question": QUESTIONS[0]["question"], "top_k": 10}))

  def test_a_stopped_run_resumes_without_repeating(self):
    """protects=finished lookups, answers and grades across three stops;
    fails_when=any of them is made twice or one is missing at the end;
    no_claim=a stop halfway through writing a line."""
    models = SeeingModels()
    self.service.failure = lambda q: "elsewhere" in q
    with self.assertRaises(ValueError):
      self.compare(models)
    self.service.failure = None
    models.stop_answers_at = 3
    with self.assertRaises(Killed):
      self.compare(models)
    self.assertTrue(3 <= len(self.log("answers")) < 8)
    models.stop_answers_at, models.stop_grades_at = None, 5
    with self.assertRaises(Killed):
      self.compare(models)
    models.stop_grades_at = None
    self.compare(models)
    # q1 once; q2 failed once and was then looked up once.
    self.assertEqual(self.service.lookups(),
                     [QUESTIONS[0]["question"]] + [QUESTIONS[1]["question"]] * 2)
    self.assertEqual((models.answered, models.judged), (8, 24))
    self.assertEqual(sum("Numbered" in p for p in models.prompts), 1)

  def test_a_failed_lookup_stops_the_run(self):
    """protects=no answer from any other search after a failed lookup, and one
    attempt only; fails_when=it retries, goes on, falls back or logs evidence;
    no_claim=how the real service fails."""
    good = self.service.from_page
    foreign = lambda q: [{**good(q)[0], "text": "Not on the page."}]
    unknown = lambda q: [{**good(q)[0], "ids": ["v999"]}]
    cases = {"HTTP 502": {"failure": lambda q: True},
             "timed out": {"delay": 0.3},
             "not on the page": {"passages": foreign},
             "not a view": {"passages": unknown},
             "no passages": {"passages": lambda q: []},
             "mode": {"mode": lambda q: "guess"}}
    for said, knobs in cases.items():
      with self.subTest(said):
        self.out = self.d / said.replace(" ", "-")
        self.service.requests.clear()
        normal = {k: getattr(self.service, k) for k in knobs}
        vars(self.service).update(knobs)
        models = SeeingModels()
        with mock.patch.object(r, "LOOKUP_TIMEOUT", 0.1 if "delay" in knobs else 30), \
            self.assertRaisesRegex(ValueError, f"q1 failed.*{said}"):
          self.compare(models)
        vars(self.service).update(normal)
        self.assertEqual(len(self.service.lookups()), 1)
        self.assertEqual((models.prompts, models.embedded), ([], []))
        self.assertEqual(self.log("evidence"), {})
        failed = (self.out / "lookup_failures.jsonl").read_text().splitlines()
        self.assertEqual(json.loads(failed[0])["question"], "q1")

  def test_a_changed_index_version_stops_the_run(self):
    """protects=all evidence coming from one index; fails_when=a new version
    mid-run or between resumes is accepted; no_claim=a rebuild that keeps the
    version number."""
    bump = lambda q: setattr(self.service, "version", 2) if "else" in q else None
    good = self.service.from_page
    self.service.passages = lambda q: bump(q) or good(q)
    models = SeeingModels()
    with self.assertRaisesRegex(ValueError, "version 2.*version 1"):
      self.compare(models)
    self.assertEqual(list(self.log("evidence")), [("q1",)])
    self.assertEqual(models.prompts, [])
    self.service.requests.clear()
    with self.assertRaisesRegex(ValueError, "version 2.*version 1"):
      self.compare(models)
    self.assertEqual(self.service.lookups(), [])

  def test_an_index_that_is_not_this_page_is_refused(self):
    """protects=running only against a ready index of all the views;
    fails_when=a building, missing or partial index is queried; no_claim=that
    equal counts mean equal texts (each lookup checks its texts)."""
    for state, count in (("building", None), ("missing", 0), ("ready", 129)):
      with self.subTest(state=state, count=count):
        self.service.state, self.service.count = state, count
        with self.assertRaisesRegex(ValueError, "--index-only"):
          self.compare(SeeingModels())
        self.assertEqual(self.service.lookups(), [])
        self.assertFalse(self.out.exists())

  def test_indexing_sends_nothing_without_yes(self):
    """protects=the page leaving the machine only on --yes; fails_when=a
    request is made without it, or other documents are sent with it;
    no_claim=what the service then does with them."""
    said, sent = [], dict(self.service.documents)
    with self.assertRaisesRegex(ValueError, "--yes"):
      r.index(self.pages, "ann", yes=False, say=said.append)
    self.assertEqual(self.service.requests, [])
    self.assertIn(f"130 views", said[0])
    self.assertIn(self.service.host, said[0])
    self.service.documents = {}
    with mock.patch.object(r, "POLL_SECONDS", 0):
      status = r.index(self.pages, "ann", yes=True, say=said.append)
    self.assertEqual((status["state"], status["documents"]), ("ready", 130))
    self.assertEqual(self.service.requests[0][:2],
                     ("PUT", f"/v1/bench/{self.id}"))
    self.assertEqual(self.service.documents, sent)

  def test_a_second_page_or_an_unusable_id_is_refused(self):
    """protects=one page under one valid profile id; fails_when=two pages, a
    slug outside the service's pattern or a repeated view code gets through;
    no_claim=other limits of the service."""
    with self.assertRaisesRegex(ValueError, "one --page"):
      r.load({**self.pages, "other": self.pages["new"]}, "ann")
    for slug in ("Ann", "a" * 68, "a/b"):
      with self.assertRaisesRegex(ValueError, "profile id"):
        r.load(self.pages, slug)
    (self.d / "p.md").write_text(page(3).replace("v002", "v001"))
    with self.assertRaisesRegex(ValueError, "v001"):
      r.load(self.pages, "ann")

  def test_the_config_names_the_service_without_secrets(self):
    """protects=what config.json records; fails_when=the token or URL
    credentials reach a file of the run, or an item is missing; no_claim=that
    the stated model names are what the service runs."""
    self.compare(SeeingModels(), service_llm="gpt-4o")
    kept = json.loads((self.out / "config.json").read_text())
    self.assertEqual(kept["retrieval"], {
      "arms": ["embed-120", "embed-10", "hipporag-10", "name"],
      "service_host": self.service.host, "profile": f"bench/{self.id}",
      "index_version": 1,
      "models": {"llm": "gpt-4o", "embedding": "text-embedding-3-small",
                 "source": "stated by the operator"}})
    for path in self.out.iterdir():
      self.assertNotIn("s3cret-token", path.read_text())
    self.assertEqual(r.host_of("https://me:pw@h.example:8/x?key=1"),
                     "h.example:8")

  def test_the_report(self):
    """protects=the counts, gains, pairs, lookup figures and costs reported;
    fails_when=they disagree with the logs; no_claim=the statistics of paired,
    tested on its own, or real costs."""
    self.service.mode = lambda q: "dense" if "else" in q else "graph"
    models = SeeingModels()
    report = self.compare(models, name_average=37.0)
    shown = lambda q, arm: int(7 in self.seen(q, arm))
    for arm in r.ARMS:
      right = shown("q1", arm) + shown("q2", arm)
      self.assertEqual(report["arms"][arm], {
        "right": right, "of": 2, "accuracy": 50.0 * right,
        "gain_over_name_average": 50.0 * right - 37.0})
    self.assertEqual(report["arms"]["hipporag-10"]["right"], 2)
    self.assertEqual(report["coverage"], {"on_page": 1, "not_on_page": 1})
    self.assertEqual(report["right_by_coverage"]["answer_on_page"]["name"], 0)
    pairs = report["hipporag-10_vs"]
    self.assertEqual(set(pairs), {"embed-120", "embed-10", "name"})
    self.assertEqual(
      (pairs["name"]["all"]["n"], pairs["name"]["all"]["wins"]), (2, 2))
    self.assertEqual(pairs["name"]["answer_on_page"]["n"], 1)
    self.assertEqual(pairs["name"]["answer_not_on_page"]["wins"], 1)
    lookups = report["lookups"]
    seconds = sorted(v["seconds"] for v in self.log("evidence").values())
    self.assertEqual((lookups["count"], lookups["p95_seconds"],
                      lookups["dense_share"], lookups["failed"]),
                     (2, seconds[1], 0.5, []))
    self.assertAlmostEqual(lookups["median_seconds"], sum(seconds) / 2,
                           delta=0.0006)    # the report rounds to 0.001
    self.assertEqual(report["indexing"]["usage"]["llm_calls"], 260)
    self.assertEqual(report["indexing"]["estimated_usd"], 0.75)
    self.assertIn("not covered by --max-usd", report["indexing"]["note"])
    self.assertIn("not measured", report["not_measured"])
    self.assertEqual((report["usd"], report["usd_with_indexing_estimate"]),
                     (0.0, 0.75))
    self.assertEqual(report, json.loads((self.out / "report.json").read_text()))
    again = self.compare(models)
    self.assertNotIn("gain_over_name_average", again["arms"]["name"])
    self.assertNotIn("name_average", again)

  def test_the_dry_run_counts_calls_and_touches_nothing(self):
    """protects=the calls by arm and an estimate before anything is paid for;
    fails_when=it opens a connection, calls a model, needs a key or writes a
    file; no_claim=that the estimated cost is what will be billed."""
    def no(*args, **kwargs):
      raise AssertionError("contacted or called")
    before = sorted(self.d.rglob("*"))
    with mock.patch.dict(os.environ, clear=True), \
        mock.patch.object(socket.socket, "connect", no), \
        mock.patch.object(gpt_structure, "gpt_request", no), \
        mock.patch.object(c.llm, "gpt_request", no), \
        mock.patch.object(c.llm, "get_text_embeddings", no), \
        mock.patch.object(memory_stream, "get_text_embedding", no):
      got = estimate.estimate(self.pages, "ann", QUESTIONS, self.d / "cache",
                              grades=5, model="gpt-4o-mini")
      text = estimate.format_estimate(got)
    self.assertEqual(sorted(self.d.rglob("*")), before)
    calls = {(row["stage"], row["arm"]): row["calls"] for row in got["rows"]}
    for arm in r.ARMS:
      self.assertEqual((calls["answers", arm], calls["grades", arm]), (2, 10))
    self.assertEqual(calls["index: extraction", "hipporag-10"], 260)
    self.assertEqual(calls["lookup: rerank", "hipporag-10"], 2)
    self.assertEqual(calls["coverage", "all"], 1)
    self.assertEqual(calls["query embeddings", "embed-10"], 2)
    self.assertNotIn(("query embeddings", "name"), calls)
    cost = {(row["stage"], row["arm"]): row["usd"] for row in got["rows"]}
    self.assertGreater(cost["answers", "embed-120"], cost["answers", "embed-10"])
    self.assertAlmostEqual(got["usd_this_process"] + got["usd_service"],
                           sum(cost.values()), places=6)
    for said in ("Rough", "hipporag-10", "--max-usd", self.id):
      self.assertIn(said, text)

  def cli(self, *args):
    """Runs `python -m benchmark compare`; returns what it printed."""
    argv = ["benchmark", "compare", "--person", "ann", "--page",
            f"new={self.pages['new']}", *args]
    out = io.StringIO()
    with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(out), \
        contextlib.redirect_stderr(out):
      try:
        cli.main()
      except SystemExit as error:
        return f"{out.getvalue()}{error.code}"
    return out.getvalue()

  def test_the_command_line_refuses_what_it_would_ignore(self):
    """protects=one page per retrieval run, no silently dropped option and the
    old required options; fails_when=any of these runs; no_claim=the run."""
    (self.d / "q.json").write_text(json.dumps(QUESTIONS))
    full = ["--questions", str(self.d / "q.json"), "--out", str(self.out),
            "--max-usd", "1"]
    flag = ["--retrieval-arms", *full]
    self.assertIn("exactly one --page",
                  self.cli(*flag, "--page", "b=missing.md"))
    for extra in (["--coverage-only"], ["--skip-coverage"], ["--name-arm"]):
      self.assertIn(f"{extra[0]} can't be used", self.cli(*flag, *extra))
    for extra in (["--dry-run"], ["--yes"], ["--index-only"],
                  ["--name-average", "37"], ["--coverage-from", "x"],
                  ["--service-llm", "gpt-4o"]):
      self.assertIn(f"{extra[0]} needs --retrieval-arms",
                    self.cli(*full, *extra))
    self.assertIn("--yes needs --index-only", self.cli(*flag, "--yes"))
    self.assertIn("required: --out, --max-usd",
                  self.cli("--questions", "q.json"))
    self.assertIn("required: --questions",
                  self.cli("--retrieval-arms", "--dry-run"))
    self.assertEqual(self.service.requests, [])
    self.assertFalse(self.out.exists())

  def test_the_command_line_indexes_and_estimates(self):
    """protects=--index-only and --dry-run running without --out or --max-usd;
    fails_when=they demand them, or index without --yes; no_claim=the paid run,
    covered through compare_retrieval."""
    (self.d / "q.json").write_text(json.dumps(QUESTIONS))
    said = self.cli("--retrieval-arms", "--index-only")
    self.assertIn("Nothing was sent", said)
    self.assertIn("Estimated", self.cli(
      "--retrieval-arms", "--dry-run", "--questions", str(self.d / "q.json")))
    self.assertEqual(self.service.requests, [])
    with mock.patch.object(r, "POLL_SECONDS", 0):
      self.assertIn('"state": "ready"',
                    self.cli("--retrieval-arms", "--index-only", "--yes"))

  def test_the_95th_percentile_is_nearest_rank(self):
    """protects=the percentile rule; fails_when=it interpolates or is off by
    one; no_claim=anything about real lookup times."""
    self.assertEqual(r.percentile95(list(range(280, 0, -1))), 266)
    self.assertEqual(r.percentile95(list(range(1, 21))), 19)
    self.assertEqual(r.percentile95([4.0]), 4.0)

  def test_saved_coverage_is_reused_only_for_the_same_page_and_questions(self):
    """protects=not paying for coverage twice; fails_when=a matching log is
    asked again, or one of another page or question set is taken;
    no_claim=that the earlier verdicts were right."""
    earlier = self.d / "earlier"
    earlier.mkdir()
    config = c.run_config("ann", {"old": self.pages["new"]}, QUESTIONS,
                          "gpt-4o-mini", "gpt-4o", 5)
    (earlier / "config.json").write_text(json.dumps(config))
    (earlier / "coverage.jsonl").write_text(
      '[["q1", "old"], "v007"]\n[["q2", "old"], "v001"]\n')
    for name, changed in (("page", {"pages": {"old": "0" * 64}}),
                          ("question", {"questions": "0" * 64})):
      with self.subTest(name):
        other = self.d / name
        other.mkdir()
        (other / "config.json").write_text(json.dumps({**config, **changed}))
        (other / "coverage.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, name):
          self.compare(SeeingModels(), coverage_from=other)
        self.assertEqual(self.service.lookups(), [])
    models = SeeingModels()
    report = self.compare(models, coverage_from=earlier)
    self.assertEqual(report["coverage"], {"on_page": 2, "not_on_page": 0})
    self.assertFalse(any("Numbered" in p for p in models.prompts))
    self.assertEqual(self.log("coverage"),
                     {("q1", "new"): "v007", ("q2", "new"): "v001"})


if __name__ == "__main__":
  unittest.main()
