"""Offline tests: python -m unittest. No API key, settings.py or povwiki needed."""
import datetime
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

try:
  import simulation_engine.settings
except ImportError:
  root = Path(__file__).resolve().parent.parent
  stub = types.ModuleType("simulation_engine.settings")
  stub.OPENAI_API_KEY, stub.DEBUG, stub.LLM_VERS = "none", False, "gpt-4o-mini"
  stub.LLM_PROMPT_DIR = f"{root}/simulation_engine/prompt_template"
  sys.modules["simulation_engine.settings"] = stub

from benchmark import arms, llm, profiles, questions, run, scoring
from simulation_engine import gpt_structure

PAGE = """# Jane Q. Doe Jr.

## Introduction

Mayor of Springfield.

## Views

""" + "\n\n".join(f"v0{i}. Doe said thing number {i} in 2025.[s01]"
                  for i in range(1, 7)) + """

v07. Doe backed the bridge in 2026.[s01][s03]

v08. Doe opposed the tunnel in July 2026.[s03]

v09. Doe said something undated.[s02]

## Sources

s01. [A, 2019](https://x.org/a), interview, April 2025.

s02. [B](https://x.org/b), letter.

s03. [C](https://x.org/c), speech, 8 July 2026.
"""


def profile():
  return profiles.parse_profile(PAGE, "jane-doe")


def question(**kw):
  return questions.Question(**{**dict(
    id="q1", person="jane-doe", date="2026-07-08",
    question="Where does Jane Q. Doe Jr. stand on the tunnel?",
    truth="Doe opposes it.", opposite="Doe supports it.",
    heldout_views=["Doe opposed the tunnel in July 2026."]), **kw})


class Profiles(unittest.TestCase):
  def test_parse(self):
    p = profile()
    self.assertEqual((p.name, p.intro), ("Jane Q. Doe Jr.", "Mayor of Springfield."))
    self.assertEqual(p.views[6].text, "Doe backed the bridge in 2026.")
    self.assertEqual(p.views[6].sources, ["s01", "s03"])

  def test_vague_dates_resolve_to_their_last_day(self):
    d = datetime.date
    for text, day in {"speech, 8 July 2026.": d(2026, 7, 8),
                      "essay, April 1950.": d(1950, 4, 30),
                      "book, 2018.": d(2018, 12, 31),
                      "book, c. 429 CE.": d(429, 12, 31),
                      "letter, c. 353 BCE.": d.min,
                      "letter.": None}.items():
      self.assertEqual(profiles.source_date(f"[T](u), {text}"), day, text)


class Arms(unittest.TestCase):
  def test_profile_arm_holds_out_the_act_and_undated_views(self):
    codes = [v.code for v in arms.views_for("profile", profile(), question())]
    self.assertEqual(codes, [f"v0{i}" for i in range(1, 7)])

  def test_heldout_text_is_dropped_even_when_redated(self):
    q = question(date="2026-12-01")
    codes = [v.code for v in arms.views_for("profile", profile(), q)]
    self.assertIn("v07", codes)
    self.assertNotIn("v08", codes)

  def test_blind_agent_and_prompt_carry_no_name(self):
    agent = arms.build_agent("blind", profile(), question(), {})
    self.assertEqual(agent.scratch, {})
    self.assertEqual(arms.mask("Will Jane Q. Doe Jr. or Doe's aide go?",
                               "Jane Q. Doe Jr."),
                     "Will this person or this person's aide go?")
    self.assertEqual(arms.mask("Will Will Smith go?", "Will Smith"),
                     "Will this person go?")


class Choice(unittest.TestCase):
  options = {"A": "Doe opposes it.", "B": "A plan Doe supports fully."}

  def test_parse(self):
    for text, label in {"A": "A", "B: A plan": "B", "option b": "B",
                        "A plan Doe supports fully.": "B"}.items():
      self.assertEqual(run.parse_choice(text, self.options), label, text)
    with self.assertRaises(ValueError):
      run.parse_choice("Neither of these", self.options)

  def test_order_is_fixed_per_question_and_varies_between_them(self):
    self.assertEqual(run.options_for(question(), 0), run.options_for(question(), 0))
    firsts = {run.options_for(question(id=str(i)), 0)["A"] for i in range(20)}
    self.assertEqual(len(firsts), 2)


class Runs(unittest.TestCase):
  config = {"task": "choice", "questions": "x", "arms": ["blind", "name", "profile"],
            "model": "stub-model", "seed": 0, "judge_model": None}

  def go(self, out, request, config=None):
    embed = lambda texts: [[1.0, float(len(t))] for t in texts]
    with mock.patch.object(gpt_structure, "gpt_request", request), \
         mock.patch.object(llm, "gpt_request", request), \
         mock.patch.object(llm, "get_text_embeddings", embed), \
         mock.patch("genagents.modules.memory_stream.get_text_embedding",
                    lambda text: [1.0, 1.0]):
      return run.run(config or self.config, [question()],
                     {"jane-doe": profile()}, Path(out), Path(out) / "cache",
                     progress=lambda *_: None)

  def test_choice_run_retries_only_errors(self):
    prompts = []

    def flaky(prompt, model="", max_tokens=0):
      prompts.append(prompt)
      if "Mayor" not in prompt:
        return "GENERATION ERROR: down"
      label = "A" if "['A: Doe opposes" in prompt else "B"
      return json.dumps({"1": {"Reasoning": "r", "Response": label}})

    with tempfile.TemporaryDirectory() as out:
      rows = self.go(out, flaky)
      self.assertEqual([bool(r.get("error")) for r in rows], [True, False, False])
      self.assertEqual([r.get("verdict") for r in rows], [None, "right", "right"])
      self.assertEqual([r["views"] for r in rows], [0, 0, 6])
      self.assertTrue(all("opposed the tunnel" not in p for p in prompts))
      blind = [p for p in prompts if "Mayor" not in p]
      self.assertTrue(blind and all("Doe" not in p for p in blind))

      prompts.clear()
      self.go(out, lambda *a, **k: prompts.append(a) or '{"Response": "A"}')
      self.assertEqual(len(prompts), 1)
      with self.assertRaises(ValueError):
        self.go(out, flaky, {**self.config, "model": "other"})

  def test_open_run_is_judged(self):
    def reply(prompt, model="", max_tokens=0):
      if "Answer to grade" in prompt:
        self.assertEqual(model, "judge")
        return '{"reason": "", "verdict": "no_answer"}'
      self.assertEqual(model, "stub-model")
      return '{"utterance": "Hard to say."}'

    with tempfile.TemporaryDirectory() as out:
      rows = self.go(out, reply, {**self.config, "task": "open",
                                  "judge_model": "judge"})
      self.assertEqual({r.get("verdict") for r in rows}, {"no_answer"})


class Generate(unittest.TestCase):
  def test_question_comes_from_a_heldout_act(self):
    reply = '{"question": "Q", "truth": "T", "opposite": "O"}'
    with mock.patch.object(llm, "gpt_request", lambda *a, **k: reply):
      q = questions.generate_question(profile(), datetime.date(2026, 7, 1), 0, "m")
    self.assertEqual((q.date, q.truth), ("2026-07-08", "T"))
    self.assertEqual(q.heldout_views, ["Doe opposed the tunnel in July 2026."])
    self.assertIsNone(
      questions.pick_heldout(profile(), datetime.date(2026, 8, 1), 0))


class Scoring(unittest.TestCase):
  def test_rates_and_paired_gaps(self):
    rows = []
    for i in range(20):
      for arm, verdict in (("name", "wrong"), ("profile", "right")):
        rows.append({"question_id": i, "person": i, "arm": arm, "verdict": verdict})
    rows.append({"question_id": 99, "person": 99, "arm": "name", "error": "x"})
    report = scoring.score(rows)
    self.assertEqual(report["errors"], 1)
    self.assertEqual(report["arms"]["name"]["right"]["n"], 20)
    gap = report["gaps"]["profile - name"]
    self.assertEqual((gap["mean"], gap["low"], gap["high"]), (100, 100, 100))

  def test_one_person_gets_a_range_over_questions(self):
    rows = [{"question_id": i, "person": "x", "arm": arm,
             "verdict": "right" if arm == "full" and i == 0 else "wrong"}
            for i in range(10) for arm in ("name", "full")]
    gap = scoring.score(rows)["gaps"]["full - name"]
    self.assertEqual((gap["mean"], gap["low"], gap["people"]), (10, 0, 1))
    self.assertGreater(gap["high"], 10)
    self.assertEqual((gap["wins"], gap["losses"], gap["p"]), (1, 0, 1.0))

  def test_exact_p(self):
    self.assertAlmostEqual(scoring.exact_p(8, 0), 0.0078125)
    self.assertAlmostEqual(scoring.exact_p(29, 15), 0.04877, 4)
    self.assertEqual(scoring.exact_p(0, 0), 1.0)


class FromTexts(unittest.TestCase):
  def test_quote_must_be_in_the_text(self):
    text = "I think the bridge should be built because the ferry is slow and old."
    item = {"id": 7, "date": "2026-01-02", "text": text}
    for quote, kept in ((text, True), ("words that he never wrote in this text at "
                                       "all, not even once", False), ("", False)):
      reply = json.dumps({"question": "Q", "truth": "T", "quote": quote})
      with mock.patch.object(llm, "gpt_request", lambda *a, **k: reply):
        q = questions.question_from_text(profile(), item, "m")
      self.assertEqual(q is not None, kept)


if __name__ == "__main__":
  unittest.main()
