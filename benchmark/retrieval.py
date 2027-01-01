"""compare --retrieval-arms: does HippoRAG choose a page's views better?

One page, four arms. Three show the agent some of the page's views and differ
only in which: today's search at 120 and at 10, and HippoRAG's 10, looked up
from the profile service. The fourth shows none. All lookups are made and saved
first, one at a time, so their times are not spoilt by each other.
"""
import hashlib
import json
import math
import statistics
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional

from benchmark import compare, llm
from benchmark.arms import build_agent
from benchmark.meter import AGENT_MODEL, JUDGE_MODEL, PRICES
from benchmark.profiles import Profile
from genagents.modules import interaction
from genagents.modules.profile_qa import (
  _PROFILE_ID, POLL_SECONDS, SYNC_CALL_TIMEOUT, SYNC_LIMIT_SECONDS, URL_ENV,
  HippoRAGRetriever, ProfileQAError, client_from_env)

ARMS = ("embed-120", "embed-10", "hipporag-10", compare.NAME_ONLY)
MAIN = "hipporag-10"
NAMESPACE = "bench"
TOP = 10
LOOKUP_TIMEOUT = 30.0
SERVICE_LLM, SERVICE_EMBEDDING = "gpt-4o-mini", "text-embedding-3-small"
NOT_MEASURED = ("The service's own model calls at lookup time (reranking and "
                "embedding the question) are not measured or in any cost here.")


class Page(NamedTuple):
  label: str
  profile: Profile
  urls: Dict[str, str]
  sha: str
  id: str         # the profile's id in the service


def load(pages: Dict[str, str], slug: str) -> Page:
  if len(pages) != 1:
    raise ValueError("--retrieval-arms takes exactly one --page")
  (label, path), = pages.items()
  if label == compare.NAME_ONLY:
    raise ValueError(f"{label!r} is the arm without a page")
  profile, urls = compare.load_page(path, slug)
  sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
  profile_id = f"{slug}-{sha[:12]}"
  if not _PROFILE_ID.fullmatch(profile_id):
    raise ValueError(
      f"{profile_id!r} can't be a profile id: --person may use a-z, 0-9, _ and "
      "-, starts with a letter or digit and has at most 67 characters")
  codes = [v.code for v in profile.views]
  repeated = sorted({code for code in codes if codes.count(code) > 1})
  if repeated or not codes:
    raise ValueError(f"the page needs views with distinct codes: {repeated}")
  return Page(label, profile, urls, sha, profile_id)


def host_of(url: str) -> str:
  """The host and port only: never credentials, a path or a query."""
  return urllib.parse.urlsplit(url).netloc.rsplit("@", 1)[-1]


def _service(timeout: float):
  client = client_from_env(timeout=timeout)
  if client is None:
    raise ValueError(f"{URL_ENV} is not set; nothing was sent.")
  return client


# Indexing

def index(pages: Dict[str, str], slug: str, *, yes: bool, say=print) -> dict:
  """Sends the page's views to the service and waits; returns its status."""
  page = load(pages, slug)
  client = _service(SYNC_CALL_TIMEOUT)
  documents = [{"id": v.code, "text": v.text, "metadata": {}}
               for v in page.profile.views]
  say(f"This sends {len(documents)} views "
      f"({sum(len(d['text']) for d in documents)} characters) to the HippoRAG "
      f"service at {host_of(client.url)} as {NAMESPACE}/{page.id}. The service "
      "sends them to its model provider and pays for that itself: --max-usd "
      "does not cover it.")
  if not yes:
    raise ValueError("Nothing was sent. Run again with --yes to continue.")
  status = client.sync(NAMESPACE, page.id, documents)
  deadline = time.monotonic() + SYNC_LIMIT_SECONDS
  while status["state"] == "building" and time.monotonic() < deadline:
    time.sleep(POLL_SECONDS)
    status = client.status(NAMESPACE, page.id)
  if status["state"] != "ready" or status.get("documents") != len(documents):
    raise ValueError(f"the index is not ready: {json.dumps(status)}")
  return status


def _ready(client, page: Page) -> dict:
  status = client.status(NAMESPACE, page.id)
  views = len(page.profile.views)
  if (status["state"] != "ready" or status.get("documents") != views
      or not isinstance(status.get("version"), int)):
    raise ValueError(
      f"{NAMESPACE}/{page.id} is {status['state']} with "
      f"{status.get('documents')} documents; the page has {views} views. "
      "Index it first with --index-only.")
  return status


# Lookups

class _Recorder:
  """A client that keeps the last reply and how long it took."""

  def __init__(self, client):
    self.client, self.reply, self.seconds = client, None, 0.0

  def evidence(self, *args):
    start = time.monotonic()
    try:
      self.reply = self.client.evidence(*args)
      return self.reply
    finally:
      self.seconds = round(time.monotonic() - start, 3)


def _code_of(passage: dict, texts: Dict[str, str]) -> str:
  codes = [i for i in passage["ids"] if isinstance(i, str) and i in texts]
  if not codes:
    raise ProfileQAError("a passage is not a view of the page")
  for code in codes:
    if texts[code] == passage["text"]:
      return code
  raise ProfileQAError("a passage's text is not on the page")


def _evidence(recorder: _Recorder, page: Page, question: str,
              version: int) -> dict:
  """One lookup, checked. There is no fallback and no second attempt."""
  agent = build_agent(compare.NAME_ONLY, page.profile, compare._NoHeldout(), {})
  found = HippoRAGRetriever(recorder, NAMESPACE, page.id, top_k=TOP,
                            fallback=None).retrieve(
    agent, [("Interviewer", question)], question)
  reply = recorder.reply
  if reply.get("mode") not in ("graph", "dense"):
    raise ProfileQAError("the reply has no known mode")
  if reply.get("version") != version:
    raise ProfileQAError(
      f"the index is now version {reply.get('version')}; this run uses "
      f"version {version}")
  if len(found) > TOP:
    raise ProfileQAError(f"the service sent more than {TOP} passages")
  texts = {v.code: v.text for v in page.profile.views}
  ranked = sorted(reply["passages"], key=lambda p: p["rank"])
  return {"ids": [_code_of(p, texts) for p in ranked], "texts": found,
          "mode": reply["mode"], "version": version,
          "seconds": recorder.seconds}


def _look_up(out: Path, client, page: Page, by_id: Dict[str, dict],
             version: int, progress) -> dict:
  """Question id -> evidence, one at a time, saved as each arrives."""
  log = compare.Log(out / "evidence.jsonl")
  recorder = _Recorder(client)
  todo = [q for q in by_id if (q,) not in log.done]
  for count, qid in enumerate(todo, 1):
    recorder.seconds = 0.0
    try:
      log.add((qid,), _evidence(recorder, page, by_id[qid]["question"], version))
    except ProfileQAError as error:
      # Kept, so that a slow or failed lookup still shows after a rerun.
      with open(out / "lookup_failures.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"question": qid, "seconds": recorder.seconds,
                            "error": str(error)}) + "\n")
      raise ValueError(f"lookup for question {qid} failed: {error}. The run "
                       "stopped; the same command resumes it.") from error
    if count % 25 == 0 or count == len(todo):
      progress(f"{count}/{len(todo)} lookups")
  return {q: log.done[q,] for q in by_id}


# Coverage from an earlier run

def reused_coverage(run_dir: Path, config: dict, sha: str,
                    ids: List[str]) -> Dict[str, str]:
  """Question id -> view code, from a run of the same page and questions."""
  run_dir = Path(run_dir)
  if not (run_dir / "config.json").exists() or not (
      run_dir / "coverage.jsonl").exists():
    raise ValueError(f"{run_dir} has no config.json and coverage.jsonl")
  earlier = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
  if earlier.get("questions") != config["questions"]:
    raise ValueError(f"{run_dir} has another question set")
  labels = [k for k, v in earlier.get("pages", {}).items() if v == sha]
  if not labels:
    raise ValueError(f"{run_dir} has no run of this page")
  done = compare.Log(run_dir / "coverage.jsonl").done
  return {q: done[q, labels[0]] for q in ids if (q, labels[0]) in done}


def _coverage(out: Path, page: Page, by_id, reused, judge_model: str,
              threads: int) -> Dict[str, bool]:
  """Question id -> whether a view of the page holds the answer."""
  log = compare.Log(out / "coverage.jsonl")
  for qid, code in reused.items():
    if (qid, page.label) not in log.done:
      log.add((qid, page.label), code)
  done = log.fill(
    [(q, page.label) for q in by_id],
    lambda k: compare.cover(by_id[k[0]], page.profile, page.urls, judge_model),
    threads)
  return {q: done[q, page.label] != "none" for q in by_id}


# Answers

class _Top:
  """Today's search, stopping at the first TOP of its ranking."""

  def retrieve(self, agent, dialogue, anchor):
    found = agent.memory_stream.retrieve([anchor], 0, n_count=TOP)
    return [node.content for nodes in found.values() for node in nodes]


class _Saved:
  """The views that were looked up, in page order like the other arms."""

  def __init__(self, profile: Profile, codes: List[str]):
    self.texts = [v.text for v in profile.views if v.code in set(codes)]

  def retrieve(self, agent, dialogue, anchor):
    return self.texts


def _agent(arm: str, page: Page, vectors: dict, found: dict):
  kind = compare.NAME_ONLY if arm == compare.NAME_ONLY else "full"
  agent = build_agent(kind, page.profile, compare._NoHeldout(), vectors)
  if arm == "embed-10":
    agent.retriever = _Top()
  elif arm == MAIN:
    agent.retriever = _Saved(page.profile, found["ids"])
  return agent


# Report

def percentile95(values: List[float]) -> float:
  """Nearest rank: the smallest value at least 95% of them do not exceed."""
  return sorted(values)[math.ceil(95 * len(values) / 100) - 1]


def _lookups(out: Path, evidence: dict) -> dict:
  seconds = [e["seconds"] for e in evidence.values()]
  failures = out / "lookup_failures.jsonl"
  return {
    "count": len(seconds),
    "median_seconds": round(statistics.median(seconds), 3),
    "p95_seconds": percentile95(seconds),
    "dense_share": round(
      sum(e["mode"] == "dense" for e in evidence.values()) / len(seconds), 3),
    # Not among the times above.
    "failed": [json.loads(line) for line in
               failures.read_text(encoding="utf-8").splitlines()]
    if failures.exists() else []}


def _indexing(usage: dict, model: str) -> dict:
  cost = None
  if model in PRICES:
    rate_in, rate_out = PRICES[model]
    cost = round((usage.get("prompt_tokens", 0) * rate_in
                  + usage.get("completion_tokens", 0) * rate_out) / 1e6, 4)
  return {"usage": usage, "model": model, "estimated_usd": cost,
          "note": "Reported by the service for its last build and priced here; "
                  "not covered by --max-usd. Embeddings made while indexing "
                  "are not in the usage."}


def _results(by_id, right, covered, name_average: Optional[float]) -> dict:
  groups = {"all": list(by_id),
            "answer_on_page": [q for q in by_id if covered[q]],
            "answer_not_on_page": [q for q in by_id if not covered[q]]}
  arms = {}
  for arm in ARMS:
    good = sum(right(q, arm) for q in by_id)
    accuracy = round(100 * good / len(by_id), 1)
    arms[arm] = {"right": good, "of": len(by_id), "accuracy": accuracy}
    if name_average is not None:
      arms[arm]["gain_over_name_average"] = round(accuracy - name_average, 1)

  def pair(other, ids):
    # In each pair "baseline" is the other arm and "other" is hipporag-10.
    return compare.paired([(by_id[q]["url"], right(q, other), right(q, MAIN))
                           for q in ids]) if ids else None
  return {
    "arms": arms,
    "coverage": {"on_page": len(groups["answer_on_page"]),
                 "not_on_page": len(groups["answer_not_on_page"])},
    "right_by_coverage": {
      group: {arm: sum(right(q, arm) for q in ids) for arm in ARMS}
      for group, ids in groups.items() if group != "all"},
    f"{MAIN}_vs": {
      other: {group: pair(other, ids) for group, ids in groups.items()}
      for other in ARMS if other != MAIN}}


# The run

def _retrieval_config(client, page: Page, version: int, llm_name: str,
                      embedding: str) -> dict:
  return {"arms": list(ARMS), "service_host": host_of(client.url),
          "profile": f"{NAMESPACE}/{page.id}", "index_version": version,
          "models": {"llm": llm_name, "embedding": embedding,
                     "source": "stated by the operator"}}


def _check_version(out: Path, version: int) -> None:
  kept = out / "config.json"
  if kept.exists():
    used = json.loads(kept.read_text()).get("retrieval", {}).get("index_version")
    if used not in (None, version):
      raise ValueError(f"the index is now version {version}; the run in {out} "
                       f"used version {used}")


def compare_retrieval(
    pages: Dict[str, str], slug: str, questions: List[dict], out: Path,
    cache: Path, *, limit_usd: float, model: str = AGENT_MODEL,
    judge_model: str = JUDGE_MODEL, grades: int = 5, threads: int = 12,
    service_llm: str = SERVICE_LLM, service_embedding: str = SERVICE_EMBEDDING,
    name_average: Optional[float] = None,
    coverage_from: Optional[Path] = None,
    progress=lambda line: print(line, file=sys.stderr)) -> dict:
  """The report. It never indexes: see `index`."""
  compare.check_questions(questions)
  page = load(pages, slug)
  client = _service(LOOKUP_TIMEOUT)
  status = _ready(client, page)
  config = compare.run_config(slug, pages, questions, model, judge_model, grades)
  by_id = {q["id"]: q for q in questions}
  reused = {} if coverage_from is None else reused_coverage(
    coverage_from, config, page.sha, list(by_id))
  config["retrieval"] = _retrieval_config(
    client, page, status["version"], service_llm, service_embedding)
  _check_version(out, status["version"])
  compare.open_run(out, config)
  interaction.LLM_VERS = model

  with compare.spending(out, limit_usd) as meter:
    evidence = _look_up(out, client, page, by_id, status["version"],
                        progress)
    covered = _coverage(out, page, by_id, reused, judge_model, threads)
    vectors = llm.embed_cached([v.text for v in page.profile.views],
                               cache / f"{slug}.json")

    def answer(key):
      qid, arm = key
      return compare.say(_agent(arm, page, vectors, evidence[qid]),
                         by_id[qid]["question"])
    right = compare.answer_and_grade(out, by_id, list(ARMS), answer,
                                     judge_model, grades, threads)

  report = {"config": config, "questions": len(by_id),
            **_results(by_id, right, covered, name_average),
            "lookups": _lookups(out, evidence),
            "indexing": _indexing(status.get("usage") or {}, service_llm),
            "usd": round(meter.spent, 4),
            "usd_all_runs": round(
              json.loads((out / "spend.json").read_text())["usd"], 4),
            "not_measured": NOT_MEASURED}
  if name_average is not None:
    report["name_average"] = name_average
  indexing = report["indexing"]["estimated_usd"]
  report["usd_with_indexing_estimate"] = (
    None if indexing is None
    else round(report["usd_all_runs"] + indexing, 4))
  (out / "report.json").write_text(json.dumps(report, indent=2))
  return report
