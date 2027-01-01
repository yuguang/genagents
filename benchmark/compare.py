"""Compares versions of one person's page on the same questions.

Generalizes the one-off donald-trump-main/main.py: any page files, the first one
the baseline. Every answer, grade and coverage verdict is appended to the run
folder as it arrives, so an interrupted run resumes and pays for nothing twice.
"""
import contextlib
import hashlib
import json
import random
import re
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

from benchmark import llm
from benchmark.arms import build_agent
from benchmark.meter import AGENT_MODEL, JUDGE_MODEL, metered
from benchmark.profiles import Profile, parse_profile
from benchmark.run import OPEN_CONTEXT
from benchmark.scoring import exact_p

NAME_ONLY = "name"
RESAMPLES = 10000
# The wording of the coverage question of donald-trump/trial.py.
COVERAGE = """Question: %s
Correct answer: %s

Numbered statements:
%s

Which single statement, read alone, would let a reader give the correct answer? A statement on the same topic that does not contain the answer does not count.
Output json: {"view": "<the code, such as v12, or none>"}"""


class _NoHeldout:
  heldout_views: List[str] = []


def source_urls(page: str) -> Dict[str, str]:
  """Source code -> address, without a fragment."""
  return {code: url.split("#")[0].rstrip("/") for code, url in
          re.findall(r"^(s\d+)\. \[.*\]\((\S+?)\)", page, re.M)}


def load_page(path: str, slug: str) -> Tuple[Profile, Dict[str, str]]:
  text = Path(path).read_text(encoding="utf-8")
  return parse_profile(text, slug), source_urls(text)


def _retry(call, times: int = 6):
  for turn in range(times):
    try:
      return call()
    except Exception:
      if turn == times - 1:
        raise


class Log:
  """Finished work by key, kept in a JSON-lines file."""

  def __init__(self, path: Path):
    self.path, self._lock = path, threading.Lock()
    self.done = {}
    if path.exists():
      for line in path.read_text(encoding="utf-8").splitlines():
        key, value = json.loads(line)
        self.done[tuple(key)] = value

  def add(self, key, value) -> None:
    with self._lock, open(self.path, "a", encoding="utf-8") as f:
      f.write(json.dumps([list(key), value], ensure_ascii=False) + "\n")
      self.done[key] = value

  def fill(self, keys, work, threads: int) -> dict:
    def one(key):
      self.add(key, _retry(lambda: work(key)))
    todo = [k for k in keys if k not in self.done]
    with ThreadPoolExecutor(max_workers=threads) as pool:
      list(pool.map(one, todo))
    return self.done


def cover(question: dict, profile: Profile, urls: Dict[str, str],
          model: str) -> str:
  """The view that holds the answer, among those citing the question's text."""
  url = question["url"].split("#")[0].rstrip("/")
  views = [v for v in profile.views if any(urls.get(s) == url for s in v.sources)]
  if not views:
    return "none"
  reply = llm.gpt_request(COVERAGE % (question["question"], question["truth"],
    "\n".join(f"{v.code}. {v.text}" for v in views)), model=model)
  code = llm.extract_first_json_dict(reply)["view"]
  if code != "none" and code not in {v.code for v in views}:
    raise ValueError(f"unknown view {code!r}")
  return code


def paired(rows: List[Tuple[str, int, int]], seed: int = 0) -> dict:
  """rows: (text the question came from, baseline right, other right). The 95%
  range resamples texts: several questions come from one, so are related."""
  by_text = defaultdict(list)
  for text, base, other in rows:
    by_text[text].append(other - base)
  wins = sum(o > b for _, b, o in rows)
  losses = sum(o < b for _, b, o in rows)
  rng, texts, means = random.Random(seed), sorted(by_text), []
  for _ in range(RESAMPLES):
    drawn = [d for t in rng.choices(texts, k=len(texts)) for d in by_text[t]]
    means.append(100 * sum(drawn) / len(drawn))
  means.sort()
  n = len(rows)
  return {"n": n, "texts": len(texts),
          "baseline": round(100 * sum(b for _, b, _ in rows) / n, 1),
          "other": round(100 * sum(o for _, _, o in rows) / n, 1),
          "gain": round(100 * (wins - losses) / n, 1),
          "low": round(means[int(0.025 * RESAMPLES)], 1),
          "high": round(means[int(0.975 * RESAMPLES) - 1], 1),
          "wins": wins, "losses": losses, "p": exact_p(wins, losses)}


def check_questions(questions: List[dict]) -> None:
  if len({q["id"] for q in questions}) != len(questions) or not questions:
    raise ValueError("questions need ids, each used once")


def run_config(slug: str, pages: Dict[str, str], questions: List[dict],
               model: str, judge_model: str, grades: int) -> dict:
  """What a run folder must agree on to be resumed."""
  sha = lambda data: hashlib.sha256(data).hexdigest()
  return {"slug": slug, "model": model, "judge_model": judge_model,
          "grades": grades,
          "questions": sha(json.dumps(questions, sort_keys=True).encode()),
          "pages": {k: sha(Path(p).read_bytes()) for k, p in pages.items()}}


def open_run(out: Path, config: dict) -> None:
  out.mkdir(parents=True, exist_ok=True)
  kept = out / "config.json"
  if kept.exists() and json.loads(kept.read_text()) != config:
    raise ValueError(f"{out} holds a run with other pages, questions or models")
  kept.write_text(json.dumps(config, indent=2))


@contextlib.contextmanager
def spending(out: Path, limit_usd: float):
  """The meter of this process; the folder's spend.json adds up every run."""
  with metered(limit_usd) as meter:
    try:
      yield meter
    finally:
      spent = json.loads((out / "spend.json").read_text())["usd"] if (
        out / "spend.json").exists() else 0
      (out / "spend.json").write_text(json.dumps(
        {"usd": spent + meter.spent + meter.held}))


def say(agent, question: str) -> str:
  said = agent.utterance([("Interviewer", question)], OPEN_CONTEXT)
  if not isinstance(said, str) or not said.strip():
    raise ValueError("no usable answer")
  return said


def answer_and_grade(out: Path, by_id: Dict[str, dict], arms: List[str], answer,
                     judge_model: str, grades: int, threads: int):
  """Has `answer((question id, arm))` written and graded for every pair, and
  returns right(question id, arm): 1 if most grades say so."""
  answers = Log(out / "answers.jsonl").fill(
    [(q, arm) for q in by_id for arm in arms], answer, threads)
  jobs = [(q, arm, k) for q in by_id for arm in arms for k in range(grades)]
  random.Random(0).shuffle(jobs)      # the judge never sees which arm it is
  verdicts = Log(out / "grades.jsonl").fill(jobs, lambda j: llm.judge(
    by_id[j[0]]["question"], by_id[j[0]]["truth"], answers[j[0], j[1]],
    judge_model), threads)
  return lambda q, arm: int(2 * sum(
    verdicts[q, arm, k] == "right" for k in range(grades)) > grades)


def compare(pages: Dict[str, str], slug: str, questions: List[dict], out: Path,
            cache: Path, *, limit_usd: float, coverage_only: bool = False,
            skip_coverage: bool = False, name_arm: bool = False, model: str = AGENT_MODEL,
            judge_model: str = JUDGE_MODEL, grades: int = 5, threads: int = 12
            ) -> dict:
  """The report. `pages` maps a label to a page file; the first is the baseline."""
  from genagents.modules import interaction
  if NAME_ONLY in pages:
    raise ValueError(f"{NAME_ONLY!r} is the arm without a page")
  check_questions(questions)
  loaded = {label: load_page(path, slug) for label, path in pages.items()}
  config = run_config(slug, pages, questions, model, judge_model, grades)
  open_run(out, config)
  interaction.LLM_VERS = model
  by_id = {q["id"]: q for q in questions}
  labels = list(pages)
  base = labels[0]
  report = {"baseline": base, "config": config}

  with spending(out, limit_usd) as meter:
    if not skip_coverage:
      covered = Log(out / "coverage.jsonl").fill(
        [(q, label) for q in by_id for label in labels],
        lambda k: cover(by_id[k[0]], *loaded[k[1]], judge_model), threads)
      has = lambda q, label: int(covered[q, label] != "none")
      report["coverage"] = {label: sum(has(q, label) for q in by_id)
                            for label in labels}
      report["coverage_vs_baseline"] = {
        label: paired([(by_id[q]["url"], has(q, base), has(q, label))
                       for q in by_id]) for label in labels[1:]}
    if not coverage_only:
      arms = labels + [NAME_ONLY] * name_arm
      vectors = {label: llm.embed_cached(
        [v.text for v in loaded[label][0].views], cache / f"{slug}.json")
        for label in labels}

      def answer(key):
        question, arm = key
        profile = loaded[arm if arm in loaded else base][0]
        agent = build_agent(NAME_ONLY if arm == NAME_ONLY else "full", profile,
                            _NoHeldout(), vectors.get(arm, {}))
        return say(agent, by_id[question]["question"])
      right = answer_and_grade(out, by_id, arms, answer, judge_model, grades,
                               threads)
      rows = lambda a, b: [(by_id[q]["url"], right(q, a), right(q, b))
                           for q in by_id]
      report["accuracy"] = {label: paired(rows(base, label))
                            for label in arms if label != base}
  report["usd"] = round(meter.spent, 4)
  (out / "report.json").write_text(json.dumps(report, indent=2))
  return report
