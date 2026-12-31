# HippoRAG Retriever Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let `utterance` retrieve memories from a HippoRAG profile service, off by default.

**Architecture:** A standard-library module `genagents/modules/profile_qa.py` holds the HTTP client, two retrieval strategies, the choice made when an agent is loaded, and the `sync` command. `GenerativeAgent` carries a `retriever`; only `_utterance_agent_desc` uses it.

**Tech Stack:** Python 3.11, `urllib`, `unittest`, `http.server` stubs.

**Spec:** https://github.com/yuguang/genagents/issues/1

## Global Constraints

- `profile_qa.py` uses the standard library only; `requirements.txt` is unchanged.
- With `HIPPORAG_URL` unset, the prompt `utterance` sends is byte-identical to before.
- `_main_agent_desc` and existing tests are unchanged. Two-space indentation.
- Namespace `genagents`; profile id is the lower-cased folder name, matching `^[a-z0-9][a-z0-9_-]{0,79}$`.
- Question: the interviewer's last two turns joined by a newline, at most the last 4,000 characters. `top_k=10`, `timeout=5.0`, `n_count=120`.
- Token from `HIPPORAG_PROFILES_TOKEN`; never in an exception or log.
- Every test states `protects=…; fails_when=…; no_claim=…`.
- No paid calls: model and embedding calls are patched, `OPENAI_API_KEY` unset.

## Review Focus

- A server that trickles headers: the caller still gets control back after the timeout.
- A redirect to another host: the token is not sent there.
- Proxy variables set while the service is on loopback: the request goes direct.
- A token or URL that makes `urllib` raise: the message does not contain the token.
- `sync` of an agent with no usable memory: nothing is sent (an empty list would remove the profile).

All five are pinned by tests in Tasks 1 and 3.

---

### Task 1: Client

**Files:** Create `genagents/modules/profile_qa.py`, `tests/test_profile_qa.py`

**Interfaces (produces):**
- `class ProfileQAError(Exception)`
- `ProfileQAClient(url: str, token: str | None = None, timeout: float = 5.0)` with `status(namespace, profile_id) -> dict`, `sync(namespace, profile_id, documents) -> dict`, `evidence(namespace, profile_id, question, top_k) -> dict`

- [x] Write tests against a `ThreadingHTTPServer` stub: request shapes and bearer header; bad JSON and wrong-shape JSON raise `ProfileQAError`; stall after headers and trickled headers return within the timeout; redirect not followed; loopback ignores proxy variables; token absent from errors.
- [x] Run `python -m unittest tests.test_profile_qa`; expect `ModuleNotFoundError`.
- [x] Implement. The request runs in a daemon thread joined with `timeout`; the body is read in pieces up to the same deadline; every failure becomes a `ProfileQAError` raised without a chained cause. Redirects are refused; loopback hosts get `ProxyHandler({})`.
- [x] Run the tests; expect OK.

### Task 2: Retrievers and wiring

**Files:** Modify `profile_qa.py`, `genagents/genagents.py`, `genagents/modules/interaction.py`, tests

**Interfaces (produces):**
- `StreamRetriever().retrieve(agent, dialogue, anchor) -> list[str]`
- `HippoRAGRetriever(client, namespace, profile_id, top_k=10, fallback=None, *, min_memories=None)`. With `min_memories` set, an agent holding that many or fewer memories at the time of the call is served by `StreamRetriever` with no request. Folder-loaded agents pass 120; direct construction (the experiment) never skips.
- `retriever_for(agent_folder) -> MemoryRetriever`, reading `HIPPORAG_URL` and `HIPPORAG_PROFILES_TOKEN`
- `GenerativeAgent.retriever`; `_utterance_agent_desc(agent, dialogue, anchor)`

- [x] Write the tests for criteria 1-6, the question rules and the folder name. Criterion 1's expected text is what the original code at `origin/main` produced for the same fixtures (captured before any change).
- [x] Run; expect failures for the missing names. The criterion 1 and 6 tests may pass already: they pin existing behaviour.
- [x] Implement, run, expect OK. Compare full prompts with the captured originals using `cmp`.

### Task 3: `sync` command and README

**Files:** Modify `profile_qa.py`, `README.md`, tests

**Interfaces (produces):** `main(argv: list[str] | None = None) -> int`; module constants `POLL_SECONDS = 2`, `SYNC_LIMIT_SECONDS = 3600`

- [x] Write tests: no `--yes` sends nothing; `--yes` sends `node_id` strings as ids, skips and counts empty contents, polls to ready; failed build, time limit, unset URL, bad folder name and no usable memory all exit non-zero.
- [x] Run; expect failures for missing `main`.
- [x] Implement. Read `memory_stream/nodes.json` directly. The command's client uses a 30-second timeout, since it uploads every memory.
- [x] Add a short README section. Run `python -m unittest discover -s tests`; expect OK.
- [x] Run `python -m genagents.modules.profile_qa sync` against a localhost stub.
