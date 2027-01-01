"""Counts what the benchmark's OpenAI calls cost and refuses one that could pass the limit.

The limit holds across threads: a call reserves the most it could cost before it is sent, and gives back what it did
not use. A failed call whose cost is unknown keeps its reservation.
"""
import contextlib
import json
import threading

# The models a run uses unless told otherwise.
AGENT_MODEL = "mlx-community/Qwen2-7B-Instruct-4bit"    # served by vLLM
JUDGE_MODEL = "gpt-6.1-terra"
# US dollars per million tokens (input, output), standard processing.
# https://developers.openai.com/api/docs/pricing, read 31 December 2026
PRICES = {"gpt-6-luna": (0.10, 0.50), "gpt-6.1-terra": (1.00, 5.00),
          "gpt-4o": (2.50, 10.00), "gpt-4o-mini": (0.15, 0.60),
          "text-embedding-3-small": (0.02, 0.0)}
OVERHEAD_TOKENS = 200


def price(model: str):
  """(input, output) per million tokens, or None if it is not listed. A name
  with a slash is a model served by our own vLLM (see gpt_request): free."""
  return (0.0, 0.0) if "/" in model else PRICES.get(model)


class OverLimit(BaseException):
  """Not an Exception: gpt_request() turns those into text and retries."""


class Meter:
  def __init__(self, limit_usd: float):
    self.limit, self.spent, self.held = limit_usd, 0.0, 0.0
    self._lock = threading.Lock()

  def _hold(self, most: float) -> None:
    with self._lock:
      if self.spent + self.held + most > self.limit:
        raise OverLimit(f"a call could cost ${most:.4f}; ${self.spent:.4f} is "
                        f"spent and ${self.held:.4f} held of ${self.limit:.2f}")
      self.held += most

  def _settle(self, most: float, cost: float) -> None:
    with self._lock:
      self.held -= most
      self.spent += cost

  def wrap(self, create):
    def metered(resource, *args, **kwargs):
      model = kwargs["model"]
      if price(model) is None:
        raise OverLimit(f"no price is listed for {model}")
      rate_in, rate_out = price(model)
      sent = kwargs.get("messages") or kwargs.get("input")
      # A tokenizer gives at most one token for each byte.
      bound = len(json.dumps(sent, ensure_ascii=False).encode()) + OVERHEAD_TOKENS
      limit = (kwargs.get("extra_body") or {}).get(
        "max_completion_tokens", kwargs.get("max_tokens"))
      if rate_out and limit is None:
        raise OverLimit(f"a call to {model} has no output limit")
      most = (bound * rate_in + (limit or 0) * rate_out) / 1e6
      self._hold(most)
      cost = most
      try:
        reply = create(resource, *args, **kwargs)
        usage = reply.usage
        cost = (usage.prompt_tokens * rate_in
                + (getattr(usage, "completion_tokens", 0) or 0) * rate_out) / 1e6
        return reply
      except Exception as error:
        if 400 <= getattr(error, "status_code", 0) < 500:
          cost = 0.0        # turned away before the model ran
        raise
      finally:
        self._settle(most, cost)
    return metered


@contextlib.contextmanager
def metered(limit_usd: float):
  """Every chat and embedding call of the openai package is counted inside."""
  from openai.resources.chat.completions import Completions
  from openai.resources.embeddings import Embeddings
  meter, originals = Meter(limit_usd), (Completions.create, Embeddings.create)
  Completions.create = meter.wrap(originals[0])
  Embeddings.create = meter.wrap(originals[1])
  try:
    yield meter
  finally:
    Completions.create, Embeddings.create = originals
