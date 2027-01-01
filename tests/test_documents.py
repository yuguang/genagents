import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from benchmark import __main__ as cli
from benchmark import documents as d
from benchmark import retrieval as r
from test_retrieval import Service, page

QUESTIONS = [
  {"id": "q1", "question": "What did Ann Example say first?", "truth": "T1",
   "url": "https://a.org/2"},
  {"id": "q2", "question": "What did Ann Example say elsewhere?", "truth": "T2",
   "url": "https://a.org/9"}]
TYPES = ("view", "source", "post")


class SeeingModels:
  """Answers with the documents its prompt held, in order; doc 3 is right."""

  def __init__(self):
    self.prompts, self.judges = [], set()

  def agent(self, prompt, model="", max_tokens=1500):
    self.prompts.append(prompt)
    seen = [w[3:-1] for w in prompt.split() if w.startswith("doc") and w[-1] == ":"]
    return json.dumps({"utterance": f"saw {','.join(seen)} "
                       f"{'RIGHT' if '3' in seen else 'WRONG'}"})

  def benchmark(self, prompt, model="", max_tokens=1500):
    self.judges.add(model)
    return json.dumps({"verdict": "right" if "RIGHT\n<End of answer>" in prompt
                       else "wrong"})


class DocumentsTest(unittest.TestCase):
  def setUp(self):
    folder = tempfile.TemporaryDirectory()
    self.addCleanup(folder.cleanup)
    self.d = Path(folder.name)
    self.out = self.d / "out"
    (self.d / "p.md").write_text(page(3))
    self.docs = [{"id": f"x{n}", "text": f"doc{n}: " + "w" * 120,
                  "metadata": {"type": TYPES[n % 3]}} for n in range(12)]
    self.file = self.d / "documents.json"
    self.file.write_text(json.dumps(self.docs))
    self.service = Service().serve(self)
    self.service.documents = {x["id"]: x["text"] for x in self.docs}
    self.service.picked = ["x5", "x3", "x0", "x1", "x2"]

  def compare(self, models, **kw):
    with mock.patch("simulation_engine.gpt_structure.gpt_request", models.agent), \
        mock.patch("benchmark.llm.gpt_request", models.benchmark):
      return d.compare_documents(
        {"new": str(self.d / "p.md")}, "ann", self.file, QUESTIONS, self.out,
        **{"limit_usd": 1, "grades": 3, "threads": 1, "max_chars": 300,
           "judge_model": "gpt-4o", "progress": lambda line: None, **kw})

  def evidence(self):
    return [json.loads(x)[1] for x in
            (self.out / "evidence.jsonl").read_text().splitlines()]

  def test_the_answer_sees_the_best_passages_that_fit_in_rank_order(self):
    """protects=which passages an answer is written from;
    fails_when=the limit is passed, a lower-ranked one takes the place of a
    better one, the order changes or the page's views are added;
    no_claim=that the limit or the order is a good choice."""
    models = SeeingModels()
    self.compare(models)
    answers = [json.loads(x)[1] for x in
               (self.out / "answers.jsonl").read_text().splitlines()]
    self.assertEqual([a.split()[1] for a in answers], ["5,3"] * 2)
    self.assertEqual([e["ids"] for e in self.evidence()], [["x5", "x3"]] * 2)
    self.assertFalse(any("said thing" in p for p in models.prompts))
    self.assertEqual(self.service.requests[1][1].split("/")[2:4],
                     ["bench", "ann-" + d.sha_of(self.file)[:12]])

  def test_the_report(self):
    """protects=the score, its range, the mix of text and the lookup figures;
    fails_when=they disagree with the logs or another judge is used;
    no_claim=the statistics of paired, tested on its own."""
    self.service.mode = lambda q: "dense" if "else" in q else "graph"
    models = SeeingModels()
    report = self.compare(models, name_average=37.0)
    self.assertEqual(report["result"], {
      "right": 2, "of": 2, "accuracy": 100.0, "low": 100.0, "high": 100.0,
      "gain_over_name_average": 63.0})
    self.assertEqual(models.judges, {"gpt-4o"})
    self.assertEqual(report["config"]["judge_model"], "gpt-4o")
    self.assertEqual(report["shown"]["characters_mean"],
                     sum(len(self.docs[i]["text"]) for i in (5, 3)))
    self.assertEqual(report["shown"]["share_of_characters"],
                     {"view": 0.5, "source": 0.0, "post": 0.5})
    self.assertEqual(report["lookups"]["dense_share"], 0.5)
    self.assertEqual(report["lookups"]["under_5_seconds"], 1.0)
    self.assertEqual(json.loads((self.out / "report.json").read_text()), report)

  def test_a_timed_out_lookup_is_tried_again_and_counted_as_slow(self):
    """protects=an unattended run against one slow lookup, without hiding it;
    fails_when=a timeout ends the run, its seconds are lost, a fourth try is
    made, or another failure is retried;
    no_claim=how long a real service needs."""
    slow = [0.3, 0.3, 0.0, 0.0]
    with mock.patch.object(r, "LOOKUP_TIMEOUT", 0.1), \
        mock.patch.object(d.time, "sleep"):
      good = self.service.from_page
      def passages(question):
        import threading
        threading.Event().wait(slow.pop(0))
        return good(question)
      self.service.passages = passages
      report = self.compare(SeeingModels())
      first, second = self.evidence()
      self.assertEqual((first["timeouts"], second["timeouts"]), (2, 0))
      self.assertGreaterEqual(first["seconds"], 0.2)
      self.assertEqual(report["lookups"]["timeouts"], 2)

      self.out = self.d / "always"
      slow[:] = [0.3] * 9
      self.service.requests.clear()
      with self.assertRaisesRegex(ValueError, "q1 failed.*timed out"):
        self.compare(SeeingModels())
      self.assertEqual(len(self.service.lookups()), 3)

      self.out, self.service.passages = self.d / "broken", good
      self.service.failure = lambda q: True
      self.service.requests.clear()
      with self.assertRaisesRegex(ValueError, "HTTP 502"):
        self.compare(SeeingModels())
      self.assertEqual(len(self.service.lookups()), 1)

  def test_a_passage_that_is_not_in_the_file_stops_the_run(self):
    """protects=answers coming only from the frozen documents;
    fails_when=a changed text or an unknown id is used;
    no_claim=nothing about a document's own truth."""
    good = self.service.from_page
    for change in ({"text": "Other."}, {"ids": ["x99"]}):
      with self.subTest(change):
        self.service.passages = lambda q: [{**good(q)[0], **change}]
        self.out = self.d / str(len(str(change)))
        with self.assertRaisesRegex(ValueError, "q1 failed.*not in the file"):
          self.compare(SeeingModels())

  def test_a_run_with_another_limit_or_index_is_refused(self):
    """protects=one folder holding one experiment;
    fails_when=it resumes with another character limit, documents or an index
    that holds fewer of them;
    no_claim=an index changed without a new version."""
    self.compare(SeeingModels())
    with self.assertRaisesRegex(ValueError, "other pages, questions"):
      self.compare(SeeingModels(), max_chars=200)
    self.service.count = 11
    with self.assertRaisesRegex(ValueError, "12"):
      self.compare(SeeingModels())

  def test_indexing_grows_in_stages_and_resumes(self):
    """protects=finished stages of a long build;
    fails_when=a stage drops earlier documents, a resumed build starts over or
    anything is sent without yes;
    no_claim=that the service keeps unchanged documents' work."""
    sizes = lambda: [len(b["documents"]) for m, _, b in self.service.requests
                     if m == "PUT"]
    args = ({"new": str(self.d / "p.md")}, "ann", self.file)
    with self.assertRaisesRegex(ValueError, "--yes"):
      d.index(*args, yes=False, say=lambda line: None)
    self.assertEqual(sizes(), [])
    self.service.documents = {}
    with mock.patch.object(r, "POLL_SECONDS", 0):
      status = d.index(*args, yes=True, stage=5, say=lambda line: None)
      self.assertEqual((sizes(), status["documents"]), ([5, 10, 12], 12))
      self.service.requests.clear()
      self.service.documents = {x["id"]: x["text"] for x in self.docs[:5]}
      d.index(*args, yes=True, stage=5, say=lambda line: None)
      self.assertEqual(sizes(), [10, 12])

  def test_a_bad_file_is_refused(self):
    """protects=against documents that can't be told apart or counted;
    fails_when=a repeated id, an empty text or a missing type is accepted;
    no_claim=that the types mean anything to the service."""
    for bad in ([], [self.docs[0]] * 2, [{**self.docs[0], "text": " "}],
                [{**self.docs[0], "metadata": {}}]):
      self.file.write_text(json.dumps(bad))
      with self.assertRaisesRegex(ValueError, "documents"):
        d.load(self.file)

  def test_the_command_line_passes_the_judge_and_the_limit(self):
    """protects=what the command runs with;
    fails_when=--documents, --max-chars or --judge-model is dropped, or
    --documents is combined with --retrieval-arms;
    no_claim=nothing about the run itself."""
    questions = self.d / "q.json"
    questions.write_text(json.dumps(QUESTIONS))
    argv = ["benchmark", "compare", "--person", "ann", "--page",
            f"new={self.d / 'p.md'}", "--questions", str(questions), "--out",
            str(self.out), "--max-usd", "1", "--documents", str(self.file),
            "--max-chars", "300", "--judge-model", "gpt-4o"]
    with mock.patch.object(d, "compare_documents", return_value={}) as run, \
        mock.patch.object(sys, "argv", argv), mock.patch("builtins.print"):
      cli.main()
    self.assertEqual(run.call_args.kwargs["judge_model"], "gpt-4o")
    self.assertEqual(run.call_args.kwargs["max_chars"], 300)
    with mock.patch.object(sys, "argv", argv + ["--retrieval-arms"]), \
        mock.patch("sys.stderr"), self.assertRaises(SystemExit):
      cli.main()


if __name__ == "__main__":
  unittest.main()
