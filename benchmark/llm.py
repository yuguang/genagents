"""The benchmark's own model calls: the judge, the question writer, embeddings."""
import json
from pathlib import Path
from typing import Dict, List

from simulation_engine.gpt_structure import (
  generate_prompt, get_text_embeddings, gpt_request)
from simulation_engine.llm_json_parser import extract_first_json_dict
from simulation_engine.settings import LLM_PROMPT_DIR


def ask_json(template: str, inputs: List[str], model: str, keys) -> Dict[str, str]:
  """Fills a prompt template and returns the JSON reply; raises if unusable."""
  prompt = generate_prompt(inputs, f"{LLM_PROMPT_DIR}/benchmark/{template}")
  reply = gpt_request(prompt, model=model)
  if reply.startswith("GENERATION ERROR"):
    raise RuntimeError(reply)
  parsed = extract_first_json_dict(reply)
  if not parsed or not all(isinstance(parsed.get(k), str) for k in keys):
    raise ValueError(f"unusable reply: {reply[:200]!r}")
  return parsed


VERDICTS = ("right", "wrong", "no_answer")


def judge(question: str, truth: str, answer: str, model: str) -> str:
  """The judge sees the fact and the answer, never which arm wrote it."""
  verdict = ask_json("judge_v1.txt", [question, truth, answer], model,
                     ("verdict",))["verdict"]
  if verdict not in VERDICTS:
    raise ValueError(f"unknown verdict {verdict!r}")
  return verdict


def embed_cached(texts: List[str], cache_file: Path) -> Dict[str, List[float]]:
  """Embeddings for `texts`, computing only those not in the cache file."""
  cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
  new = [t for t in dict.fromkeys(texts) if t not in cache]
  if new:
    cache.update(zip(new, get_text_embeddings(new)))
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(cache))
  return cache
