# Retrieval Arms Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** `compare --retrieval-arms` answers the same questions about one page with four choices of views, with HippoRAG's choice looked up from the profile service.

**Architecture:** `benchmark/retrieval.py` holds the new run; `benchmark/estimate.py` the dry run. `compare.py` keeps its behaviour and lends both its config, spend and answer-and-grade helpers. The service is reached only through `ProfileQAClient` and `HippoRAGRetriever`.

**Tech Stack:** Python 3.11, standard library, `unittest`. No new dependencies.

**Spec:** https://github.com/yuguang/genagents/issues/2 (code part only; the experiment is not run, so the change is "Part of #2").

## Global Constraints

- Arms, in order: `embed-120`, `embed-10`, `hipporag-10`, `name`. Ten is fixed.
- Namespace `bench`, profile id `<slug>-<first 12 hex of the page's sha256>`, document id = view code.
- Lookup timeout 30 s, one attempt, no fallback. A failed lookup stops the run.
- Without the flag, `compare` writes the same bytes as before.
- No paid call, no real service, no private data in the repository. Tests use invented people.
- Each test states its card: `protects=…; fails_when=…; no_claim=…`.
- Two-space indent, small functions. `requirements.txt` and existing tests unchanged.

## Review Focus

- The service returns text that is not on the page, or ids of other documents: refuse, log nothing.
- A lookup fails or times out: recorded in `lookup_failures.jsonl`, so a slow lookup is not hidden by the rerun.
- The index is rebuilt between resumes: stop, naming both versions.
- Indexing is asked for without `--yes`, or implicitly by a run: nothing is sent.
- A coverage log from another page or question set is offered for reuse: refuse before anything is spent.

---

### Task 1: Pin today's behaviour, then share compare's helpers

**Files:** Create `tests/test_retrieval.py`; modify `benchmark/compare.py`.

**Produces:**
- `check_questions(questions) -> None`
- `run_config(slug, pages, questions, model, judge_model, grades) -> dict` (same key order)
- `open_run(out: Path, config: dict) -> None` (refuses a folder with another config, else writes it)
- `spending(out: Path, limit_usd: float)` context manager yielding the `Meter`, adding to `spend.json`
- `answer_and_grade(out, by_id, arms, answer, judge_model, grades, threads) -> right(question_id, arm) -> int`
- `say(agent, question: str) -> str`
- `Log.add(key, value)`

- [x] Test `ExistingCompareTest.test_outputs_are_as_before`: two pages, `name_arm`, fakes; literal `config.json` and `report.json`, a hash of every prompt and log line. Written and seen passing on the unchanged code (characterization), so the values are today's.
- [x] Test `test_a_folder_from_before_resumes_without_a_call`: literal old config and logs; no model call, same report.
- [x] Refactor; both still pass.

### Task 2: Index, look up, answer, report

**Files:** Create `benchmark/retrieval.py`; test `tests/test_retrieval.py`.

**Produces:**
- `ARMS`, `NAMESPACE`, `TOP = 10`, `LOOKUP_TIMEOUT = 30.0`
- `load(pages, slug) -> Page(profile, urls, sha, label, id)`; refuses two pages, a bad id, repeated view codes
- `index(pages, slug, *, yes, say=print) -> dict` (the status)
- `compare_retrieval(pages, slug, questions, out, cache, *, limit_usd, model, judge_model, grades, threads, service_llm, service_embedding, name_average=None, coverage_from=None) -> dict`
- `percentile95(values) -> float` (nearest rank)

Run folder: `config.json` (old keys plus `retrieval`: arms, `service_host`, `profile`, `index_version`, `models`), `evidence.jsonl` (`[[qid], {ids, texts, mode, version, seconds}]`), `lookup_failures.jsonl`, then `coverage.jsonl`, `answers.jsonl`, `grades.jsonl`, `spend.json`, `report.json`.

Decisions: views go into the prompt in page order for every page arm, so only the choice differs; `evidence.jsonl` keeps HippoRAG's rank order. Order of work: check the service, the coverage source and the folder; all lookups; then paid calls.

- [x] Tests with a stub service on localhost: view counts and prompt lines of each arm (`embed-10` is the first 10 of the 120's ranking); stopped run resumes with no repeated lookup, answer or grade; failed, slow and foreign-text lookups stop the run without retry or fallback; version change; not ready or wrong document count; index needs `yes`; config records host only; report numbers; coverage reuse; percentile.
- [x] See them fail (no module), implement, see them pass.

### Task 3: Dry run

**Files:** Create `benchmark/estimate.py`; test `tests/test_retrieval.py`.

**Produces:** `estimate(pages, slug, questions, cache, *, model, judge_model, grades, service_llm, service_embedding, coverage_from=None) -> dict` with `rows: [{stage, arm, calls, model, usd, measured}]`, `usd_this_process`, `usd_service`, `assumptions`; `format_estimate(dict) -> str`.

- [x] Test: calls by arm for a known page and question set; no socket is opened, no model called, no file written.
- [x] Fail, implement, pass. Tokens are characters / 4; the assumptions are printed.

### Task 4: Command line and README

**Files:** Modify `benchmark/__main__.py`, `README.md`; test `tests/test_retrieval.py`.

Options: `--retrieval-arms`, `--index-only`, `--yes`, `--dry-run`, `--name-average`, `--coverage-from`, `--service-llm` (gpt-4o-mini), `--service-embedding` (text-embedding-3-small). Refused: a second `--page`; `--coverage-only`, `--skip-coverage`, `--name-arm` with the flag; the new options without it. `--out` and `--max-usd` are not needed to index or estimate.

- [x] Test the refusals and that `compare` without `--out` still says it is required.
- [x] Fail, implement, pass. README: index, dry run, run.
- [x] Full suite; thread and timing tests 20 times; end-to-end rehearsal on localhost; commit, push, PR.
