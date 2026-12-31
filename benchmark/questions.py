"""Question sets: the ones povwiki already holds, and new ones for any profile.

Every question is about one held-out act: what a person said or did on `date`.
povwiki's own sets are read in place and never copied into this repository.
"""
import datetime
import json
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from benchmark.profiles import Profile, slug_key

BUILT_IN = ("round25", "round26")
MIN_PRIOR_VIEWS = 6


@dataclass
class Question:
  id: str
  person: str  # slug of the profile
  date: str    # ISO date of the held-out act
  question: str
  truth: str
  opposite: Optional[str] = None  # needed for the forced-choice task
  heldout_views: List[str] = field(default_factory=list)

  @property
  def day(self) -> datetime.date:
    return datetime.date.fromisoformat(self.date)


def _read(path):
  return json.loads(Path(path).read_text(encoding="utf-8"))


def load_questions(name: str, povwiki_dir: str, profiles: Dict[str, Profile]
                   ) -> Tuple[List[Question], List[str]]:
  """Returns (questions, ids left out because the person has no profile now)."""
  keys = Path(povwiki_dir) / "loop" / "answer-keys"
  if name == "round25":
    items = {i["id"]: i for i in _read(keys / "round25" / "items_all.json")}
    rows = [r for n in range(4)
            for r in _read(keys / "round25" / f"qw_out_{n}.json")
            if not r.get("skip")]
  elif name == "round26":
    items = {i["qid"]: i for i in _read(keys / "round26" / "items_fresh.json")}
    rows = _read(keys / "round26" / "q_fresh.json")
  else:
    questions = [Question(**row) for row in _read(name)]
    return ([q for q in questions if q.person in profiles],
            [q.id for q in questions if q.person not in profiles])

  slugs = {slug_key(slug): slug for slug in profiles}
  questions, missing = [], []
  for row in rows:
    item = items[row.get("qid", row["id"])]
    slug = slugs.get(item["id"])
    if slug is None:
      missing.append(item["id"])
      continue
    questions.append(Question(
      f"{name}-{item['id']}", slug, item["date"], row["question"],
      row["truth"], row.get("opposite"), item["heldout_views"]))
  return questions, missing


def save_questions(questions: List[Question], path: str) -> None:
  Path(path).parent.mkdir(parents=True, exist_ok=True)
  Path(path).write_text(
    json.dumps([asdict(q) for q in questions], indent=2, ensure_ascii=False),
    encoding="utf-8")


def pick_heldout(profile: Profile, since: datetime.date, seed: int):
  """One act at random: all views resting on one source dated `since` or later,
  with at least MIN_PRIOR_VIEWS older views. None if the profile has no such act.
  """
  acts = {}
  for view in profile.views:
    day = profile.dates.get(view.sources[0])
    if day and day >= since and profile.view_date(view) == day:
      acts.setdefault((view.sources[0], day), []).append(view)
  # Vague dates resolve to the end of their month or year, which can be in the
  # future; such an act cannot be placed in time.
  acts = [(day, views) for (_, day), views in sorted(acts.items())
          if day <= datetime.date.today()
          and len(profile.views_before(day)) >= MIN_PRIOR_VIEWS]
  if not acts:
    return None
  return random.Random(f"{seed}:{profile.slug}").choice(acts)


def generate_question(profile: Profile, since: datetime.date, seed: int,
                      model: str) -> Optional[Question]:
  """Has `model` write one forced-choice question about a held-out act."""
  from benchmark.llm import ask_json
  act = pick_heldout(profile, since, seed)
  if act is None:
    return None
  day, views = act
  texts = [v.text for v in views]
  row = ask_json("question_v1.txt",
                 [profile.name, profile.intro, "\n".join(f"- {t}" for t in texts)],
                 model, ("question", "truth", "opposite"))
  return Question(f"gen-{profile.slug}-{day}", profile.slug, day.isoformat(),
                  row["question"], row["truth"], row["opposite"], texts)


def question_from_text(profile: Profile, item: dict, model: str
                       ) -> Optional[Question]:
  """Has `model` write one question from an original text, never the profile.

  `item` has id, date and text. None if the text holds no view of the person's
  own, or if the quote behind the answer is not in it word for word.
  """
  from benchmark.llm import ask_json
  row = ask_json("question_text_v1.txt", [profile.name, item["text"]], model,
                 ("question", "truth", "quote"))
  plain = lambda t: re.sub(r"\W+", " ", t).strip().lower()
  quote = plain(row["quote"])
  if (not row["question"] or not row["truth"] or len(quote.split()) < 10
      or quote not in plain(item["text"])):
    return None
  return Question(f"text-{profile.slug}-{item['id']}", profile.slug,
                  item["date"], row["question"], row["truth"])
