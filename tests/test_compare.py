import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from benchmark import compare as c
from benchmark import passages
from benchmark.meter import Meter, OverLimit

PAGE = """# Ann Example

## Introduction

Engineer.

## Views

v01. In 2020, Example said A.[s01]

v02. In 2021, Example said B.[s02]

## Sources

s01. [One [x]](https://a.org/1), post, 1 May 2020.

s02. [Two](https://a.org/2#part), post, 1 May 2021.
"""


def reply(prompt, completion):
  return types.SimpleNamespace(usage=types.SimpleNamespace(
    prompt_tokens=prompt, completion_tokens=completion))


class MeterTest(unittest.TestCase):
  def call(self, meter, create, **kw):
    return meter.wrap(create)(None, **{"model": "gpt-4o", "messages": ["hi"],
                                       "max_tokens": 1000, **kw})

  def test_counts_actual_cost(self):
    m = Meter(1)
    self.call(m, lambda *a, **k: reply(1000, 100))
    self.assertAlmostEqual(m.spent, 0.0035)
    self.assertAlmostEqual(m.held, 0)

  def test_refuses_before_sending(self):
    sent = []
    with self.assertRaises(OverLimit):
      self.call(Meter(0.005), lambda *a, **k: sent.append(1))
    self.assertEqual(sent, [])

  def test_unknown_model_and_unbounded_output_are_refused(self):
    with self.assertRaises(OverLimit):
      self.call(Meter(1), None, model="new-model")
    with self.assertRaises(OverLimit):
      Meter(1).wrap(None)(None, model="gpt-4o", messages=[])

  def test_failure_keeps_the_most_it_could_cost_unless_turned_away(self):
    def fail(status):
      def create(*a, **k):
        error = RuntimeError("x")
        error.status_code = status
        raise error
      return create
    m = Meter(1)
    with self.assertRaises(RuntimeError):
      self.call(m, fail(429))
    self.assertEqual(m.spent, 0)
    with self.assertRaises(RuntimeError):
      self.call(m, fail(500))
    self.assertGreater(m.spent, 0.01)


class CompareTest(unittest.TestCase):
  def test_source_urls(self):
    self.assertEqual(c.source_urls(PAGE), {"s01": "https://a.org/1",
                                           "s02": "https://a.org/2"})

  def test_paired(self):
    got = c.paired([("a", 0, 1)] * 6 + [("b", 1, 1)] * 4)
    self.assertEqual((got["wins"], got["losses"], got["gain"]), (6, 0, 60.0))
    self.assertAlmostEqual(got["p"], 0.03125)
    self.assertEqual((got["low"], got["high"]), (0.0, 100.0))

  def test_coverage_only_resumes_and_refuses_other_settings(self):
    with tempfile.TemporaryDirectory() as d:
      d = Path(d)
      (d / "a.md").write_text(PAGE)
      (d / "b.md").write_text(PAGE.replace("said B", "said C"))
      pages = {"base": str(d / "a.md"), "new": str(d / "b.md")}
      qs = [{"id": "q1", "question": "?", "truth": "C", "url": "https://a.org/2"},
            {"id": "q2", "question": "?", "truth": "D", "url": "https://a.org/9"}]
      asked = []
      def gpt(prompt, model):
        asked.append(prompt)
        return json.dumps({"view": "v02" if "said C" in prompt else "none"})
      with mock.patch.object(c.llm, "gpt_request", gpt):
        run = lambda q: c.compare(pages, "ann", q, d / "out", d, limit_usd=1,
                                  coverage_only=True)
        report = run(qs)
        self.assertEqual(report["coverage"], {"base": 0, "new": 1})
        self.assertNotIn("v01.", asked[0])      # only views citing the text
        self.assertEqual(len(asked), 2)         # nothing asked for q2
        run(qs)
        self.assertEqual(len(asked), 2)
        with self.assertRaises(ValueError):
          run(qs[:1])


class PassagesTest(unittest.TestCase):
  def test_split_keeps_every_sentence(self):
    text = " ".join(f"Sentence number {n} is here." for n in range(100))
    parts = passages.split(text, 500)
    self.assertEqual(" ".join(parts), text)
    self.assertLessEqual(max(map(len, parts)), 500)

  def test_problem(self):
    good = {"question": "What did Ann Example say in 2020?", "truth": "A.",
            "quote": "one two three four five six seven eight"}
    text = "Zero one, two three four five six seven eight nine."
    self.assertIsNone(passages.problem(good, text, "Example"))
    self.assertEqual(passages.problem({**good, "quote": "one two"}, text,
                                      "Example"), "quote")
    self.assertEqual(passages.problem(
      {**good, "question": "What does the text say of Example?"}, text,
      "Example"), "wording")

  def test_a_rate_limit_is_waited_out_and_a_refusal_gives_no_questions(self):
    item = {"question": "What did Example say?", "truth": "T",
            "quote": "one two three four five six seven eight"}
    good = json.dumps({"items": [item]})
    texts = [{"url": u, "title": "t", "date": "d",
              "text": f"{u} one two three four five six seven eight. " * 30}
             for u in ("yes", "no")]
    failed = []

    def request(prompt, model):
      if "no one two" in prompt:
        return "I can't help with that."
      if not failed:
        failed.append(1)
        return "GENERATION ERROR: 429"
      return good
    with mock.patch.object(passages.llm, "gpt_request", request), \
        mock.patch.object(passages.time, "sleep") as sleep, \
        mock.patch.object(passages.llm, "get_text_embeddings",
                          lambda rows: [[1.0] for _ in rows]):
      drawn, _, dropped = passages.write_questions("Ann Example", texts, 1, [])
    self.assertEqual(drawn[0]["url"], "yes")
    self.assertEqual(dropped, {"unusable reply": 1})
    sleep.assert_called_once_with(2)

  def test_known_questions_do_not_come_again(self):
    item = lambda n: {"question": f"What did Example say of {n}?", "truth": f"T{n}",
                      "quote": "one two three four five six seven eight"}
    vec = lambda rows: [[float("of 1" in r), float("of 2" in r)] for r in rows]
    reply = json.dumps({"items": [item(1), item(2)]})
    texts = [{"url": "u", "title": "t", "date": "d",
              "text": "one two three four five six seven eight. " * 30}]
    with mock.patch.object(passages.llm, "gpt_request", lambda p, model: reply), \
        mock.patch.object(passages.llm, "get_text_embeddings", vec):
      drawn, kept, dropped = passages.write_questions(
        "Ann Example", texts, 1, ["What did Example say of 1? T1"])
    self.assertEqual([q["truth"] for q in drawn], ["T2"])
    self.assertEqual(dropped, {"too close": 1})


if __name__ == "__main__":
  unittest.main()
