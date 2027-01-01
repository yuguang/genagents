"""compare --retrieval-arms --dry-run: the calls and a rough cost, sending nothing."""
import json
import math
from pathlib import Path
from typing import Dict, List, Optional

from benchmark import compare, retrieval
from benchmark.meter import (
  AGENT_MODEL, JUDGE_MODEL, OVERHEAD_TOKENS, PRICES, price)
from benchmark.run import OPEN_CONTEXT
from simulation_engine.settings import LLM_PROMPT_DIR

CHARS_PER_TOKEN = 4
EMBEDDING = "text-embedding-3-small"
EMBED_BATCH = 256
ANSWER_TOKENS, GRADE_TOKENS, COVERAGE_TOKENS = 130, 60, 15
ANSWER_CHARS = 500          # an answer of at most 90 words
FRAME_CHARS = 200           # headings and speaker names around a prompt
# HippoRAG's prompts: fixed characters and reply tokens of each call.
NER_CHARS, NER_TOKENS = 700, 80
TRIPLE_CHARS, TRIPLE_TOKENS = 2200, 200
RERANK_CHARS, RERANK_TOKENS = 11500, 150
INDEX_EMBEDDED = 3          # passages, entities and facts, times the views' text
MAX_REPLY_TOKENS = 1500

ROUGH = [
  "Tokens are counted as characters / 4; the meter counts what is billed.",
  f"Replies: {ANSWER_TOKENS} tokens an answer, {GRADE_TOKENS} a grade.",
  "Rough: indexing. Two extraction calls a view; prompt sizes are read off "
  "HippoRAG's prompts, reply sizes are guessed, and its embeddings are taken "
  f"as {INDEX_EMBEDDED} times the views' text.",
  "Rough: lookups. One rerank call each (none if the service finds no facts) "
  "and two question embeddings, inside the service.",
  "A fresh run with no retries is assumed; a resumed run pays only for the "
  "rest.",
]


def _usd(rates, chars_in: float, tokens_out: float = 0) -> Optional[float]:
  if rates is None:
    return None
  rate_in, rate_out = rates
  return (chars_in / CHARS_PER_TOKEN * rate_in + tokens_out * rate_out) / 1e6


def _row(stage, arm, calls, model, chars_in=0, tokens_out=0, where="here"):
  """`chars_in` and `tokens_out` are totals over all the row's calls."""
  # A slash means free only here; the service may buy such a model.
  rates = price(model) if model and where == "here" else PRICES.get(model)
  usd = _usd(rates, chars_in, tokens_out) if model else 0.0
  return {"stage": stage, "arm": arm, "calls": calls, "model": model,
          "usd": usd, "where": where}


def _template(name: str) -> int:
  return len(Path(f"{LLM_PROMPT_DIR}/{name}").read_text(encoding="utf-8"))


def _service_rows(views: List[str], questions, llm_name, embedding) -> list:
  texts = list(dict.fromkeys(views))
  chars = sum(map(len, texts))
  asked = sum(len(q["question"]) for q in questions)
  n = len(questions)
  row = lambda *a: _row(a[0], retrieval.MAIN, *a[1:], where="service")
  return [
    row("index: extraction", 2 * len(texts), llm_name,
        len(texts) * (NER_CHARS + TRIPLE_CHARS) + 2 * chars,
        len(texts) * (NER_TOKENS + TRIPLE_TOKENS)),
    row("index: embeddings", None, embedding, INDEX_EMBEDDED * chars),
    row("lookup: rerank", n, llm_name, n * RERANK_CHARS + asked,
        n * RERANK_TOKENS),
    row("lookup: embeddings", 2 * n, embedding, 2 * asked)]


def _coverage_rows(page, questions, judge_model: str, reused) -> list:
  calls, chars = 0, 0
  for q in questions:
    url = q["url"].split("#")[0].rstrip("/")
    cited = [v for v in page.profile.views
             if any(page.urls.get(s) == url for s in v.sources)]
    if cited and q["id"] not in reused:
      calls += 1
      chars += len(compare.COVERAGE % (q["question"], q["truth"], "\n".join(
        f"{v.code}. {v.text}" for v in cited)))
  return [_row("coverage", "all", calls, judge_model, chars,
               calls * COVERAGE_TOKENS)]


def _answer_rows(page, questions, views: List[str], model: str,
                 judge_model: str, grades: int) -> list:
  n = len(questions)
  asked = sum(len(q["question"]) for q in questions)
  fixed = (_template("generative_agent/interaction/utternace/utterance_v1.txt")
           + len(OPEN_CONTEXT) + len(page.profile.intro)
           + len(page.profile.name) + FRAME_CHARS)
  mean = sum(len(v) + 1 for v in views) / len(views)
  shown = {"embed-120": 120, "embed-10": retrieval.TOP,
           retrieval.MAIN: retrieval.TOP, compare.NAME_ONLY: 0}
  graded = (n * (_template("benchmark/judge_v1.txt") + ANSWER_CHARS) + asked
            + sum(len(q["truth"]) for q in questions))
  rows = []
  for arm in retrieval.ARMS:
    if arm.startswith("embed-"):
      rows.append(_row("query embeddings", arm, n, EMBEDDING,
                       asked + n * FRAME_CHARS / 4))
    rows.append(_row("answers", arm, n, model,
                     n * (fixed + min(shown[arm], len(views)) * mean) + asked,
                     n * ANSWER_TOKENS))
    rows.append(_row("grades", arm, n * grades, judge_model, grades * graded,
                     n * grades * GRADE_TOKENS))
  return rows


def _headroom(questions, judge_model: str, threads: int) -> float:
  """What the meter can hold at once: every thread on its largest grade."""
  chars = (_template("benchmark/judge_v1.txt") + 2 * ANSWER_CHARS
           + max(len(q["question"]) + len(q["truth"]) for q in questions))
  rate_in, rate_out = price(judge_model)
  most = ((chars + OVERHEAD_TOKENS) * rate_in
          + MAX_REPLY_TOKENS * rate_out) / 1e6
  return threads * most


def estimate(pages: Dict[str, str], slug: str, questions: List[dict],
             cache: Path, *, model: str = AGENT_MODEL,
             judge_model: str = JUDGE_MODEL, grades: int = 5, threads: int = 12,
             service_llm: str = retrieval.SERVICE_LLM,
             service_embedding: str = retrieval.SERVICE_EMBEDDING,
             coverage_from: Optional[Path] = None) -> dict:
  """Reads the page, the questions and the caches. Contacts nobody."""
  compare.check_questions(questions)
  page = retrieval.load(pages, slug)
  reused = {} if coverage_from is None else retrieval.reused_coverage(
    coverage_from,
    compare.run_config(slug, pages, questions, model, judge_model, grades),
    page.sha, [q["id"] for q in questions])
  views = [v.text for v in page.profile.views]
  cached = cache / f"{slug}.json"
  known = json.loads(cached.read_text()) if cached.exists() else {}
  new = [t for t in dict.fromkeys(views) if t not in known]
  rows = (_service_rows(views, questions, service_llm, service_embedding)
          + [_row("lookup: requests", retrieval.MAIN, len(questions), None)]
          + _coverage_rows(page, questions, judge_model, reused)
          + [_row("view embeddings", "embed-*",
                  math.ceil(len(new) / EMBED_BATCH), EMBEDDING,
                  sum(map(len, new)))]
          + _answer_rows(page, questions, views, model, judge_model, grades))
  total = lambda where: sum(r["usd"] or 0 for r in rows if r["where"] == where)
  return {"profile": f"{retrieval.NAMESPACE}/{page.id}", "views": len(views),
          "questions": len(questions), "rows": rows,
          "usd_this_process": total("here"), "usd_service": total("service"),
          "unpriced": sorted({r["model"] for r in rows if r["usd"] is None}),
          "headroom": _headroom(questions, judge_model, threads),
          "assumptions": ROUGH}


def format_estimate(got: dict) -> str:
  lines = [f"Dry run: nothing sent or written. {got['questions']} questions, "
           f"{got['views']} views, profile {got['profile']}.", "",
           f"{'Stage':20} {'Arm':12} {'Calls':>7}  {'Model':23} {'USD':>8}"]
  for r in got["rows"]:
    calls = "batched" if r["calls"] is None else r["calls"]
    usd = "unknown" if r["usd"] is None else f"{r['usd']:.4f}"
    lines.append(f"{r['stage']:20} {r['arm']:12} {calls:>7}  "
                 f"{r['model'] or '(no model)':23} {usd:>8}")
  total = got["usd_this_process"] + got["usd_service"]
  lines += [
    "", f"Estimated in this process (under --max-usd): "
    f"${got['usd_this_process']:.2f}",
    f"Estimated in the service (NOT under --max-usd; limit its OpenAI project): "
    f"${got['usd_service']:.2f}",
    f"Estimated total: ${total:.2f}",
    f"Set --max-usd at least ${got['headroom']:.2f} above the first figure: the "
    "meter holds the most each call in flight could cost."]
  if got["unpriced"]:
    lines.append(f"No price listed for {', '.join(got['unpriced'])}: not in the "
                 "totals.")
  return "\n".join(lines + [""] + got["assumptions"])
