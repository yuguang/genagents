"""Retrieving an agent's memories from a HippoRAG profile service.

  python -m genagents.modules.profile_qa sync <agent_folder> --yes

Standard library only: HippoRAG needs a newer openai than this project pins, so
the two talk over HTTP.
"""
import argparse
import ipaddress
import json
import logging
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Protocol

logger = logging.getLogger(__name__)

NAMESPACE = "genagents"
URL_ENV = "HIPPORAG_URL"
TOKEN_ENV = "HIPPORAG_PROFILES_TOKEN"
STREAM_COUNT = 120        # memories StreamRetriever gives a chat turn
QUESTION_LIMIT = 4000     # characters the service accepts
POLL_SECONDS = 2
SYNC_LIMIT_SECONDS = 60 * 60
SYNC_CALL_TIMEOUT = 30.0  # the upload carries every memory
_PROFILE_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,79}")
# The error codes the service documents; nothing else it sends is repeated.
_CODES = ("unauthorized", "not_indexed", "building", "too_large", "model_error")


class ProfileQAError(Exception):
  """The service refused, timed out, failed or sent something unreadable."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
  # A followed redirect would carry the Authorization header with it.
  def redirect_request(self, *args, **kwargs):
    return None


def _is_loopback(host):
  if host == "localhost":
    return True
  try:
    return ipaddress.ip_address(host or "").is_loopback
  except ValueError:
    return False


def _http_error(error):
  try:
    code = json.loads(error.read(4096))["detail"]["code"]
  except Exception:
    code = None
  return f"HTTP {error.code}" + (f" {code}" if code in _CODES else "")


def _exchange(request, timeout):
  """One request and its parsed JSON reply."""
  deadline = time.monotonic() + timeout
  handlers = [_NoRedirect()]
  if _is_loopback(urllib.parse.urlsplit(request.full_url).hostname):
    handlers.append(urllib.request.ProxyHandler({}))
  opener = urllib.request.build_opener(*handlers)
  with opener.open(request, timeout=timeout) as response:
    body = bytearray()
    while True:
      piece = response.read1(65536)
      if not piece:
        break
      body += piece
      if time.monotonic() > deadline:
        raise TimeoutError()
  return json.loads(body)


class ProfileQAClient:
  """Adapter over the service's HTTP API. `timeout` is for a whole call."""

  def __init__(self, url, token=None, timeout=5.0):
    self.url = url.rstrip("/")
    self.token = token
    self.timeout = timeout

  def status(self, namespace, profile_id):
    return self._status("GET", namespace, profile_id)

  def sync(self, namespace, profile_id, documents):
    return self._status("PUT", namespace, profile_id, {"documents": documents})

  def evidence(self, namespace, profile_id, question, top_k):
    reply = self._call("POST", namespace, profile_id,
                       {"question": question, "top_k": top_k}, "/evidence")
    found = reply.get("passages")
    if not isinstance(found, list) or not all(
        isinstance(p, dict) and isinstance(p.get("text"), str)
        and isinstance(p.get("rank"), int) and isinstance(p.get("ids"), list)
        for p in found):
      raise ProfileQAError("the reply has no usable passages")
    return reply

  def _status(self, method, namespace, profile_id, payload=None):
    reply = self._call(method, namespace, profile_id, payload)
    if not isinstance(reply.get("state"), str):
      raise ProfileQAError("the reply has no profile state")
    return reply

  def _call(self, method, namespace, profile_id, payload=None, suffix=""):
    path = "/v1/%s/%s%s" % (urllib.parse.quote(namespace, safe=""),
                            urllib.parse.quote(profile_id, safe=""), suffix)
    outcome = []

    def run():
      # Messages name the failure by type or status only: urllib's own text can
      # quote a header, and so the token.
      try:
        if urllib.parse.urlsplit(self.url).scheme not in ("http", "https"):
          outcome.append((False, "the service URL must start with http:// or https://"))
          return
        headers = {"Content-Type": "application/json"}
        if self.token:
          headers["Authorization"] = f"Bearer {self.token}"
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(self.url + path, data, headers,
                                         method=method)
        outcome.append((True, _exchange(request, self.timeout)))
      except urllib.error.HTTPError as error:
        outcome.append((False, _http_error(error)))
      except urllib.error.URLError as error:
        reason = error.reason
        outcome.append((False, getattr(reason, "strerror", None)
                        or type(reason).__name__))
      except Exception as error:
        outcome.append((False, type(error).__name__))

    # urllib's timeout applies to each socket operation, so a server that keeps
    # trickling bytes would never trip it. Waiting on a thread bounds the call.
    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(self.timeout)
    if not outcome:
      outcome = [(False, f"timed out after {self.timeout:g}s")]
    ok, value = outcome[0]
    if ok and not isinstance(value, dict):
      ok, value = False, "the reply is not a JSON object"
    if not ok:
      if value in ("TimeoutError", "timeout"):
        value = f"timed out after {self.timeout:g}s"
      raise ProfileQAError(f"{method} {path}: {value}")
    return value


class MemoryRetriever(Protocol):
  """Chooses the memories an agent sees when it speaks."""

  def retrieve(self, agent, dialogue, anchor: str) -> list[str]:
    ...


class StreamRetriever:
  """The agent's own memory stream, ranked by embedding similarity."""

  def retrieve(self, agent, dialogue, anchor):
    retrieved = agent.memory_stream.retrieve([anchor], 0, n_count=STREAM_COUNT)
    if len(retrieved) == 0:
      return []
    return [node.content for node in list(retrieved.values())[0]]


class HippoRAGRetriever:
  """Passages from the profile service, for the interviewer's last two turns.

  With no `fallback`, a failure raises ProfileQAError. With `min_memories`, an
  agent holding that many memories or fewer is read from its stream instead.
  """

  def __init__(self, client, namespace, profile_id, top_k=10, fallback=None,
               *, min_memories=None):
    self.client = client
    self.namespace = namespace
    self.profile_id = profile_id
    self.top_k = top_k
    self.fallback = fallback
    self.min_memories = min_memories

  def retrieve(self, agent, dialogue, anchor):
    # Counted now, not at load: memories can be added in between.
    if (self.min_memories is not None
        and len(agent.memory_stream.seq_nodes) <= self.min_memories):
      return StreamRetriever().retrieve(agent, dialogue, anchor)
    try:
      return self._passages(agent, dialogue)
    except ProfileQAError as error:
      if self.fallback is None:
        raise
      logger.warning("HippoRAG retrieval failed (%s); using the memory stream.",
                     error)
      return self.fallback.retrieve(agent, dialogue, anchor)

  def _passages(self, agent, dialogue):
    name = agent.get_fullname()
    turns = [str(row[1]) for row in dialogue if row[0] != name]
    question = "\n".join(turns[-2:])[-QUESTION_LIMIT:]
    if not question.strip():
      raise ProfileQAError("the dialogue has no interviewer turn")
    found = self.client.evidence(self.namespace, self.profile_id, question,
                                 self.top_k)["passages"]
    if not found:
      raise ProfileQAError("the service returned no passages")
    return [p["text"] for p in sorted(found, key=lambda p: p["rank"])]


def profile_id_for(agent_folder):
  """The folder's name, which unlike the agent's id survives a reload."""
  name = os.path.basename(os.path.abspath(agent_folder)).lower()
  if not _PROFILE_ID.fullmatch(name):
    raise ValueError(
      f"the folder name {name!r} can't be a profile id: use up to 80 of a-z, "
      "0-9, _ and -, starting with a letter or digit")
  return name


def client_from_env(**kwargs):
  """A client for HIPPORAG_URL, or None when it is unset."""
  url = os.environ.get(URL_ENV)
  if not url:
    return None
  return ProfileQAClient(url, os.environ.get(TOKEN_ENV) or None, **kwargs)


def retriever_for(agent_folder):
  """The retriever of an agent loaded from `agent_folder`."""
  client = client_from_env()
  if client is None:
    return StreamRetriever()
  try:
    profile_id = profile_id_for(agent_folder)
  except ValueError as error:
    logger.warning("Not using HippoRAG: %s.", error)
    return StreamRetriever()
  return HippoRAGRetriever(client, NAMESPACE, profile_id,
                           fallback=StreamRetriever(),
                           min_memories=STREAM_COUNT)


def _documents(agent_folder):
  """One document per memory that has text, and how many had none."""
  path = os.path.join(agent_folder, "memory_stream", "nodes.json")
  with open(path, encoding="utf-8") as file:
    nodes = json.load(file)
  documents = [{"id": str(node["node_id"]), "text": node["content"],
                "metadata": {}}
               for node in nodes if str(node["content"] or "").strip()]
  return documents, len(nodes) - len(documents)


def _sync(agent_folder, yes):
  """Sends the folder's memories and waits for the index. Returns the exit code."""
  def fail(message):
    print(message, file=sys.stderr)
    return 1

  client = client_from_env(timeout=SYNC_CALL_TIMEOUT)
  if client is None:
    return fail(f"{URL_ENV} is not set; nothing was sent.")
  try:
    profile_id = profile_id_for(agent_folder)
    documents, skipped = _documents(agent_folder)
  except (OSError, ValueError, KeyError, TypeError) as error:
    return fail(f"Can't sync {agent_folder}: {error}")
  if skipped:
    print(f"Skipped {skipped} memories with no content.")
  if not documents:
    # An empty list would remove the profile's index.
    return fail(f"{agent_folder} has no memories with content; nothing was sent.")
  host = urllib.parse.urlsplit(client.url).netloc.rsplit("@", 1)[-1]
  print(f"This sends {len(documents)} memories to the HippoRAG service at "
        f"{host}, which sends them to its model provider.", flush=True)
  if not yes:
    return fail("Nothing was sent. Run again with --yes to continue.")
  try:
    status = client.sync(NAMESPACE, profile_id, documents)
    deadline = time.monotonic() + SYNC_LIMIT_SECONDS
    while status["state"] == "building" and time.monotonic() < deadline:
      time.sleep(POLL_SECONDS)
      status = client.status(NAMESPACE, profile_id)
  except ProfileQAError as error:
    return fail(f"Sync of {NAMESPACE}/{profile_id} failed: {error}. "
                "A build that had started may still be running.")
  print(json.dumps(status, indent=2))
  if status["state"] == "building":
    return fail(f"Gave up after {SYNC_LIMIT_SECONDS / 60:g} minutes; "
                "the service is still building.")
  return 0 if status["state"] == "ready" else 1


def main(argv=None):
  parser = argparse.ArgumentParser(
    prog="python -m genagents.modules.profile_qa",
    description=f"Index an agent's memories in the service at {URL_ENV}.")
  commands = parser.add_subparsers(dest="command", required=True)
  sync = commands.add_parser("sync", help="send every memory and wait")
  sync.add_argument("agent_folder")
  sync.add_argument("--yes", action="store_true",
                    help="agree to send the memories")
  args = parser.parse_args(argv)
  return _sync(args.agent_folder, args.yes)


if __name__ == "__main__":
  sys.exit(main())
