"""compare --documents: HippoRAG over more than the page's views.

One arm. The profile service holds the documents of a saved file, such as a
page's views with the full text of its sources and the person's posts. Each
answer sees the best-ranked ones that fit in a number of characters. The page
gives only the name and the introduction, as in the other arms.
"""
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

from benchmark import compare, retrieval
from benchmark.arms import build_agent
from benchmark.meter import AGENT_MODEL, JUDGE_MODEL
from genagents.modules import interaction
from genagents.modules.profile_qa import (
  ProfileQAError, SYNC_CALL_TIMEOUT, SYNC_LIMIT_SECONDS)

ARM = "all-hipporag"
MAX_CHARS = 20000
TOP_K = 200               # the most the service gives; MAX_CHARS cuts it
STAGE = 500
TRIES = 3


def sha_of(path) -> str:
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path) -> List[dict]:
  """The file's documents: [{id, text, metadata: {type, ...}}]."""
  documents = json.loads(Path(path).read_text(encoding="utf-8"))
  usable = all(x["text"].strip() and x["metadata"].get("type")
               for x in documents)
  if (not documents or not usable
      or len({x["id"] for x in documents}) != len(documents)):
    raise ValueError("the documents need distinct ids, a text and a "
                     "metadata.type")
  return documents


def _page(pages: Dict[str, str], slug: str, path) -> retrieval.Page:
  """The page, under the profile id of the documents instead of its own."""
  page = retrieval.load(pages, slug)
  return page._replace(id=f"{slug}-{sha_of(path)[:12]}")


# Indexing

def index(pages: Dict[str, str], slug: str, path, *, yes: bool,
          stage: int = STAGE, say=print) -> dict:
  """Sends the documents in growing lists, so that a build that fails loses one
  stage only: the service keeps what it extracted from unchanged documents."""
  page, documents = _page(pages, slug, path), load(path)
  client = retrieval._service(SYNC_CALL_TIMEOUT)
  say(f"This sends {len(documents)} documents "
      f"({sum(len(x['text']) for x in documents)} characters) to the HippoRAG "
      f"service at {retrieval.host_of(client.url)} as "
      f"{retrieval.NAMESPACE}/{page.id}. The service sends them to its model "
      "provider and pays for that itself: --max-usd does not cover it.")
  if not yes:
    raise ValueError("Nothing was sent. Run again with --yes to continue.")
  status = _settled(client, page)
  done = status.get("documents") or 0
  while done < len(documents):
    count = min(done + stage, len(documents))
    start = time.monotonic()
    client.sync(retrieval.NAMESPACE, page.id, documents[:count])
    status = _settled(client, page)
    if status["state"] != "ready" or status.get("documents") != count:
      raise ValueError(f"the index is not ready: {json.dumps(status)}")
    done = count
    say(f"{done}/{len(documents)} documents, "
        f"{time.monotonic() - start:.0f} s")
  return status


def _settled(client, page) -> dict:
  """The status once no build is running."""
  deadline = time.monotonic() + SYNC_LIMIT_SECONDS
  while True:
    status = client.status(retrieval.NAMESPACE, page.id)
    if status["state"] != "building" or time.monotonic() > deadline:
      return status
    time.sleep(retrieval.POLL_SECONDS)


# Lookups

def _fitting(passages: List[dict], texts: Dict[str, str],
             max_chars: int) -> List[str]:
  """The ids of the best passages, in rank order, up to the first too many."""
  ids, used = [], 0
  for passage in sorted(passages, key=lambda p: p["rank"]):
    same = [i for i in passage["ids"] if texts.get(i) == passage["text"]]
    if not same:
      raise ProfileQAError("a passage is not in the file")
    used += len(passage["text"])
    if used > max_chars:
      break
    ids.append(same[0])
  if not ids:
    raise ProfileQAError("no passages fit")
  return ids


def _lookup(client, page, question: str, texts, version: int,
            max_chars: int) -> dict:
  """One lookup. Only a timeout is tried again, and its time is counted."""
  start = time.monotonic()
  for timeouts in range(TRIES):
    try:
      reply = client.evidence(retrieval.NAMESPACE, page.id, question, TOP_K)
      break
    except ProfileQAError as error:
      if "timed out" not in str(error) or timeouts == TRIES - 1:
        raise
  seconds = round(time.monotonic() - start, 3)
  if reply.get("mode") not in ("graph", "dense"):
    raise ProfileQAError("the reply has no known mode")
  if reply.get("version") != version:
    raise ProfileQAError(f"the index is now version {reply.get('version')}; "
                         f"this run uses version {version}")
  return {"ids": _fitting(reply["passages"], texts, max_chars),
          "mode": reply["mode"], "version": version, "seconds": seconds,
          "timeouts": timeouts}


def _look_up(out: Path, client, page, by_id, texts, version: int,
             max_chars: int, progress) -> Dict[str, dict]:
  log = compare.Log(out / "evidence.jsonl")
  todo = [q for q in by_id if (q,) not in log.done]
  for count, qid in enumerate(todo, 1):
    try:
      log.add((qid,), _lookup(client, page, by_id[qid]["question"], texts,
                              version, max_chars))
    except ProfileQAError as error:
      raise ValueError(f"lookup for question {qid} failed: {error}. The run "
                       "stopped; the same command resumes it.") from error
    if count % 25 == 0 or count == len(todo):
      progress(f"{count}/{len(todo)} lookups")
  return {q: log.done[q,] for q in by_id}


class _Saved:
  """The passages that were looked up, best first."""

  def __init__(self, texts: List[str]):
    self.texts = texts

  def retrieve(self, agent, dialogue, anchor):
    return self.texts


# Report

def _result(by_id, right, name_average: Optional[float]) -> dict:
  # Against an arm that is never right, the gain's range is the score's range.
  score = compare.paired([(q["url"], 0, right(qid, ARM))
                          for qid, q in by_id.items()])
  result = {"right": score["wins"], "of": score["n"],
            "accuracy": score["other"], "low": score["low"],
            "high": score["high"]}
  if name_average is not None:
    result["gain_over_name_average"] = round(score["other"] - name_average, 1)
  return result


def _shown(evidence, documents) -> dict:
  """How much text an answer saw, and of which type."""
  kind = {x["id"]: x["metadata"]["type"] for x in documents}
  size = {x["id"]: len(x["text"]) for x in documents}
  shown = [i for e in evidence.values() for i in e["ids"]]
  chars = Counter()
  for i in shown:
    chars[kind[i]] += size[i]
  return {"passages_mean": round(len(shown) / len(evidence), 1),
          "characters_mean": round(sum(chars.values()) / len(evidence)),
          "share_of_characters": {
            k: round(chars[k] / sum(chars.values()), 3)
            for k in dict.fromkeys(kind.values())}}


def _lookups(out: Path, evidence) -> dict:
  found = retrieval._lookups(out, evidence)
  del found["failed"]         # a timeout is in the times here
  seconds = [e["seconds"] for e in evidence.values()]
  return {**found, "under_5_seconds": round(
            sum(s < 5 for s in seconds) / len(seconds), 3),
          "timeouts": sum(e["timeouts"] for e in evidence.values())}


def compare_documents(
    pages: Dict[str, str], slug: str, path, questions: List[dict], out: Path, *,
    limit_usd: float, max_chars: int = MAX_CHARS, model: str = AGENT_MODEL,
    judge_model: str = JUDGE_MODEL, grades: int = 5, threads: int = 12,
    service_llm: str = retrieval.SERVICE_LLM,
    service_embedding: str = retrieval.SERVICE_EMBEDDING,
    name_average: Optional[float] = None,
    progress=lambda line: print(line, file=sys.stderr)) -> dict:
  """The report. It never indexes: see `index`."""
  compare.check_questions(questions)
  page, documents = _page(pages, slug, path), load(path)
  texts = {x["id"]: x["text"] for x in documents}
  client = retrieval._service(retrieval.LOOKUP_TIMEOUT)
  status = client.status(retrieval.NAMESPACE, page.id)
  if status["state"] != "ready" or status.get("documents") != len(documents):
    raise ValueError(
      f"{retrieval.NAMESPACE}/{page.id} is {status['state']} with "
      f"{status.get('documents')} documents; the file has {len(documents)}. "
      "Index it first with --index-only.")
  config = compare.run_config(slug, pages, questions, model, judge_model, grades)
  config["documents"] = {"sha": sha_of(path), "max_chars": max_chars}
  config["retrieval"] = {**retrieval._retrieval_config(
    client, page, status["version"], service_llm, service_embedding),
    "arms": [ARM]}
  compare.open_run(out, config)
  interaction.LLM_VERS = model
  by_id = {q["id"]: q for q in questions}

  with compare.spending(out, limit_usd) as meter:
    evidence = _look_up(out, client, page, by_id, texts, status["version"],
                        max_chars, progress)

    def answer(key):
      agent = build_agent(compare.NAME_ONLY, page.profile, compare._NoHeldout(),
                          {})
      agent.retriever = _Saved([texts[i] for i in evidence[key[0]]["ids"]])
      return compare.say(agent, by_id[key[0]]["question"])
    right = compare.answer_and_grade(out, by_id, [ARM], answer, judge_model,
                                     grades, threads)
  report = {"config": config, "result": _result(by_id, right, name_average),
            "shown": _shown(evidence, documents),
            "lookups": _lookups(out, evidence), "usd": round(meter.spent, 4),
            "not_measured": retrieval.NOT_MEASURED}
  (out / "report.json").write_text(json.dumps(report, indent=2))
  return report
