"""Scores a run: a rate per arm and paired gaps, with 95% bootstrap ranges."""
import random
from collections import defaultdict
from typing import Dict, List

RESAMPLES = 2000


def _range(by_person: Dict[str, List[float]], seed: int = 0):
  """Mean and 95% range in points of 100, resampling people, not questions."""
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
          "n": len(values), "people": len(people)}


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
        report["gaps"][f"{arm} - {base}"] = _range(by_person)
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
    lines += ["", "| Gap in right answers | Questions | Points |", "|---|---|---|"]
    lines += [f"| {k} | {v['n']} | {cell(v)} |" for k, v in report["gaps"].items()]
  lines += ["", "In 100 answers, with 95% ranges from resampling people."]
  if report["errors"]:
    lines.append(f"{report['errors']} answers failed and are not scored; "
                 "run the same command again to retry them.")
  return "\n".join(lines)
