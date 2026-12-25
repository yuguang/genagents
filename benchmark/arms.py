"""Turns a profile into a GenerativeAgent, one per arm of the experiment.

blind    no name, no profile: what the question's wording gives away
name     name and introduction only: what the model already knows
profile  plus every view dated before the held-out act: the profile's own value
full     plus the whole page as it is today, which may hold the answer itself
"""
import difflib
import re
from typing import Dict, List

from benchmark.profiles import Profile, View
from benchmark.questions import Question
from genagents.genagents import GenerativeAgent
from genagents.modules.memory_stream import MemoryStream

ARMS = ("blind", "name", "profile", "full")

_SUFFIXES = {"Jr.", "Sr.", "Jr", "Sr", "II", "III", "IV"}
# Names that are also ordinary sentence openers.
_WORDS = {"Will", "May", "The"}


def views_for(arm: str, profile: Profile, question: Question) -> List[View]:
  if arm == "full":
    return profile.views
  if arm != "profile":
    return []
  # The date split removes the held-out act. The text check is a second guard,
  # for an act that was re-dated on the page after the question was written.
  return [v for v in profile.views_before(question.day)
          if not any(_same(v.text, held) for held in question.heldout_views)]


def _same(a: str, b: str) -> bool:
  matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
  return matcher.quick_ratio() > 0.8 and matcher.ratio() > 0.8


def mask(text: str, name: str) -> str:
  """Replaces the person's name, full or in part, with "this person"."""
  parts = [p for p in name.split() if p not in _SUFFIXES]
  targets = [name, " ".join(parts)] + [
    p for p in parts if len(p) > 2 and p[0].isupper() and p not in _WORDS]
  for target in sorted(set(targets), key=len, reverse=True):
    text = re.sub(rf"(?<!\w){re.escape(target)}(?!\w)", "this person", text)
  return re.sub(r"\bthis person(?: this person)+\b", "this person", text)


def build_agent(arm: str, profile: Profile, question: Question,
                embeddings: Dict[str, List[float]]) -> GenerativeAgent:
  agent = GenerativeAgent()
  if arm == "blind":
    return agent
  first, _, last = profile.name.rpartition(" ")
  agent.update_scratch({"first_name": first or last,
                        "last_name": last if first else "",
                        "introduction": profile.intro})
  views = views_for(arm, profile, question)
  if arm != "name" and not views:
    raise ValueError(f"{profile.slug} has no views for the {arm} arm")
  # Pages are in date order, so position stands in for time. Importance is
  # uniform: retrieval (top 120 nodes) then ranks by relevance alone.
  nodes = [{"node_id": i, "node_type": "observation", "content": v.text,
            "importance": 50, "created": i, "last_retrieved": i,
            "pointer_id": None} for i, v in enumerate(views)]
  agent.memory_stream = MemoryStream(
    nodes, {v.text: embeddings[v.text] for v in views})
  return agent
