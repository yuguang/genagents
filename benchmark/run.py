"""Asks agents the questions and records every answer."""
import json
import random
import re
import difflib
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

from benchmark import llm
from benchmark.arms import build_agent, mask, views_for
from benchmark.profiles import Profile
from benchmark.questions import Question
from genagents.modules import interaction

OPEN_CONTEXT = ("The interviewer refers to you by name, in the third person. "
                "Answer as yourself, in at most 90 words, and take a clear "
                "position if you have one.")


def options_for(question: Question, seed: int) -> Dict[str, str]:
  """The two options in an order fixed per question, so all arms see the same."""
  options = [question.truth, question.opposite]
  random.Random(f"{seed}:{question.id}").shuffle(options)
  return dict(zip("AB", options))


def parse_choice(response: str, options: Dict[str, str]) -> str:
  match = re.match(r"\W*(?:option\s+)?([AB])\s*(?:[:.)]|$)", response, re.I)
  if match:
    return match.group(1).upper()
  # The label was dropped: accept only a clear match with one option's text.
  ratio = {k: difflib.SequenceMatcher(None, response.lower(), v.lower()).ratio()
           for k, v in options.items()}
  best = max(ratio, key=ratio.get)
  if ratio[best] < 0.6 or ratio[best] - min(ratio.values()) < 0.1:
    raise ValueError(f"cannot tell which option was chosen: {response[:200]!r}")
  return best


def answer(task: str, arm: str, profile: Profile, question: Question,
           embeddings: dict, seed: int, judge_model: str) -> dict:
  agent = build_agent(arm, profile, question, embeddings)
  hide = (lambda t: mask(t, profile.name)) if arm == "blind" else (lambda t: t)
  text = hide(question.question)
  if task == "choice":
    options = options_for(question, seed)
    output = agent.categorical_resp(
      {text: [f"{k}: {hide(v)}" for k, v in options.items()]})
    if not output["responses"]:
      raise RuntimeError("the model gave no usable answer")
    chosen = parse_choice(output["responses"][0], options)
    return {"response": options[chosen], "chosen": chosen,
            "reasoning": (output["reasonings"] or [""])[0],
            "verdict": "right" if options[chosen] == question.truth else "wrong"}
  response = agent.utterance([("Interviewer", text)], OPEN_CONTEXT)
  return {"response": response,
          "verdict": llm.judge(question.question, question.truth, response,
                               judge_model)}


def read_rows(out: Path) -> List[dict]:
  """The last row for each question and arm, so a retry replaces its error."""
  path = out / "results.jsonl"
  if not path.exists():
    return []
  rows = {}
  for line in path.read_text(encoding="utf-8").splitlines():
    row = json.loads(line)
    rows[(row["question_id"], row["arm"])] = row
  return list(rows.values())


def run(config: dict, questions: List[Question], profiles: Dict[str, Profile],
        out: Path, cache: Path, threads: int = 8, progress=print) -> List[dict]:
  """Answers what is missing in `out`, and returns the rows for this config."""
  out.mkdir(parents=True, exist_ok=True)
  config_file = out / "config.json"
  if config_file.exists() and json.loads(config_file.read_text()) != config:
    raise ValueError(f"{out} holds a run with other settings; use another --out")
  config_file.write_text(json.dumps(config, indent=2))

  # Every agent uses the one model of this run, whatever settings.py says.
  interaction.LLM_VERS = config["model"]

  done = {(r["question_id"], r["arm"]) for r in read_rows(out)
          if not r.get("error")}
  jobs = [(q, arm) for q in questions for arm in config["arms"]
          if (q.id, arm) not in done]

  needed = {}
  for q, arm in jobs:
    texts = [v.text for v in views_for(arm, profiles[q.person], q)]
    needed.setdefault(q.person, []).extend(texts)
  embeddings = {}
  for person, texts in needed.items():
    embeddings[person] = (
      llm.embed_cached(texts, cache / f"{person}.json") if texts else {})

  lock = threading.Lock()

  def work(q, arm):
    row = {"question_id": q.id, "person": q.person, "arm": arm,
           "question": q.question, "truth": q.truth,
           "views": len(views_for(arm, profiles[q.person], q))}
    try:
      row.update(answer(config["task"], arm, profiles[q.person], q,
                        embeddings[q.person], config["seed"],
                        config["judge_model"]))
    except Exception as error:
      row["error"] = f"{type(error).__name__}: {error}"
    with lock, open(out / "results.jsonl", "a", encoding="utf-8") as f:
      f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row

  with ThreadPoolExecutor(max_workers=threads) as pool:
    futures = [pool.submit(work, q, arm) for q, arm in jobs]
    for count, future in enumerate(as_completed(futures), 1):
      row = future.result()
      if row.get("error"):
        progress(f"{row['question_id']} {row['arm']}: {row['error']}")
      elif count % 25 == 0 or count == len(jobs):
        progress(f"{count}/{len(jobs)} answers")

  wanted = {(q.id, arm) for q in questions for arm in config["arms"]}
  order = {arm: i for i, arm in enumerate(config["arms"])}
  rows = [r for r in read_rows(out) if (r["question_id"], r["arm"]) in wanted]
  return sorted(rows, key=lambda r: (order[r["arm"]], r["question_id"]))
