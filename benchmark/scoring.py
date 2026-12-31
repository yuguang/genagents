"""Scores a run: a rate per arm and paired gaps, with 95% bootstrap ranges."""
import math
import random
from collections import defaultdict
from typing import Dict, List

RESAMPLES = 2000


def _range(by_person: Dict[str, List[float]], seed: int = 0):
  """Mean and 95% range in points of 100, resampling people, not questions.

  With one person there is nobody to resample, so the questions are, and the
  range speaks for that person only.
  """
  count = len(by_person)
  if count == 1:
    by_person = dict(enumerate([v] for vs in by_person.values() for v in vs))
  people = sorted(by_person)
  values = [v for p in people for v in by_person[p]]
  rng = random.Random(seed)
  means = []
  for _ in range(RESAMPLES):
    drawn = [v for p in rng.choices(people, k=len(people)) for v in by_person[p]]
    means.append(100 * sum(drawn) / len(drawn))
  means.sort()
  return {"mean": round(100 * sum(values) / len(values), 1),
          "low": round(means[int(0.025 * RESAMPLES)], 1),
          "high": round(means[int(0.975 * RESAMPLES) - 1], 1),
          "n": len(values), "people": count}


def exact_p(wins: int, losses: int) -> float:
  """Two-sided exact McNemar test on the questions where two arms differ."""
  n = wins + losses
  tail = sum(math.comb(n, k) for k in range(max(wins, losses), n + 1))
  return min(1.0, 2 * tail / 2 ** n)


def score(rows: List[dict]) -> dict:
  """`rows` are results.jsonl entries. Rows with an error are counted, not scored."""
  arms = list(dict.fromkeys(r["arm"] for r in rows))
  good = {(r["question_id"], r["arm"]): r for r in rows if not r.get("error")}
  report = {"arms": {}, "gaps": {},
            "errors": sum(1 for r in rows if r.get("error"))}

  for arm in arms:
    outcomes = {}
    for verdict in ("right", "wrong", "no_answer"):
      by_person = defaultdict(list)
      for (_, a), r in good.items():
        if a == arm:
          by_person[r["person"]].append(float(r["verdict"] == verdict))
      if by_person:
        outcomes[verdict] = _range(by_person)
    if outcomes:
      report["arms"][arm] = outcomes

  # Same questions on both sides, so the wording's difficulty cancels out.
  for arm in arms:
    for base in arms:
      if arms.index(base) >= arms.index(arm):
        continue
      by_person = defaultdict(list)
      for (qid, a), r in good.items():
        other = good.get((qid, base))
        if a == arm and other:
          by_person[r["person"]].append(
            float(r["verdict"] == "right") - float(other["verdict"] == "right"))
      if by_person:
        gaps = [v for vs in by_person.values() for v in vs]
        wins, losses = gaps.count(1.0), gaps.count(-1.0)
        report["gaps"][f"{arm} - {base}"] = {
          **_range(by_person), "wins": wins, "losses": losses,
          "p": exact_p(wins, losses)}
  return report


def format_report(report: dict, config: dict) -> str:
  def cell(x):
    return f"{x['mean']} ({x['low']} to {x['high']})"
  lines = [f"Task: {config['task']} | questions: {config['questions']} | "
           f"model: {config['model']}"
           + (f" | judge: {config['judge_model']}"
              if config["task"] == "open" else " | chance: 50"), "",
           "| Arm | Questions | Right | Wrong | No answer |", "|---|---|---|---|---|"]
  for arm, o in report["arms"].items():
    lines.append(f"| {arm} | {o['right']['n']} | {cell(o['right'])} | "
                 f"{cell(o['wrong'])} | {cell(o['no_answer'])} |")
  if report["gaps"]:
    lines += ["", "| Gap in right answers | Questions | Points | Only first right "
              "| Only second right | Exact p |", "|---|---|---|---|---|---|"]
    lines += [f"| {k} | {v['n']} | {cell(v)} | {v['wins']} | {v['losses']} | "
              f"{v['p']:.2g} |" for k, v in report["gaps"].items()]
  single = any(o["right"]["people"] == 1 for o in report["arms"].values())
  lines += ["", "In 100 answers, with 95% ranges from resampling "
            + ("questions: one person, so this says nothing about others."
               if single else "people.")]
  if report["errors"]:
    lines.append(f"{report['errors']} answers failed and are not scored; "
                 "run the same command again to retry them.")
  return "\n".join(lines)
