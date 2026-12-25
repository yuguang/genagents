"""Reads POV Wiki profiles (launch/pov-docs/*.md in a povwiki checkout).

A profile is `# Name`, `## Introduction`, `## Views` (v01. ... .[s01][s02]) and
`## Sources` (s01. [Title](url), kind, date.). Nothing is written back.
"""
import calendar
import datetime
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

DEFAULT_POVWIKI_DIR = os.environ.get(
  "POVWIKI_DIR", str(Path(__file__).resolve().parents[2] / "povwikidemo"))

MONTHS = {name: i for i, name in enumerate(calendar.month_name) if name}
_MONTH = "|".join(MONTHS)
_DATE = re.compile(
  rf"(?:(?:(\d{{1,2}}) )?({_MONTH}) |(?<=, )|(?<=, c\. ))(\d{{1,4}})( B?CE)?\.\s*$")


def slug_key(text: str) -> str:
  return re.sub(r"[^a-z0-9]", "", text.lower())


def source_date(line: str) -> Optional[datetime.date]:
  """The latest day the source's date can mean, or None if it has none.

  "April 1950" counts as 30 April and "2018" as 31 December, so a vague date
  never lets a view slip in ahead of the act it might postdate.
  """
  match = _DATE.search(line)
  if not match:
    return None
  day, month, year, era = match.groups()
  if era == " BCE":
    return datetime.date.min
  year = int(year)
  month = MONTHS[month] if month else 12
  try:
    return datetime.date(
      year, month, int(day) if day else calendar.monthrange(year, month)[1])
  except ValueError:
    return None


@dataclass
class View:
  code: str
  text: str
  sources: List[str]


@dataclass
class Profile:
  slug: str
  name: str
  intro: str
  views: List[View]
  # Source code -> latest possible date (None when undated).
  dates: Dict[str, Optional[datetime.date]] = field(default_factory=dict)

  def view_date(self, view: View) -> Optional[datetime.date]:
    """Date of the view's newest source; None if any source is undated."""
    dates = [self.dates.get(code) for code in view.sources]
    return max(dates) if dates and None not in dates else None

  def views_before(self, day: datetime.date) -> List[View]:
    """Views whose sources are all dated strictly before `day`."""
    return [v for v in self.views
            if self.view_date(v) is not None and self.view_date(v) < day]


def parse_profile(text: str, slug: str) -> Profile:
  title, *parts = re.split(r"^## ", text, flags=re.M)
  sections = {}
  for part in parts:
    heading, _, body = part.partition("\n")
    sections[heading.strip()] = body.strip()
  if not title.startswith("# ") or not {"Introduction", "Views",
                                        "Sources"} <= set(sections):
    raise ValueError(f"{slug}: not a POV page")

  views = []
  for code, body in re.findall(r"^(v\d+)\. (.*)$", sections["Views"], re.M):
    match = re.search(r"((?:\[s\d+\])+)\s*$", body)
    if not match:
      raise ValueError(f"{slug}: {code} cites no source")
    views.append(View(code, body[:match.start()].strip(),
                      re.findall(r"s\d+", match.group(1))))
  dates = {code: source_date(line) for code, line in
           re.findall(r"^(s\d+)\. (.*)$", sections["Sources"], re.M)}
  return Profile(slug, title[2:].strip(), sections["Introduction"], views, dates)


def load_profiles(povwiki_dir: str = DEFAULT_POVWIKI_DIR) -> Dict[str, Profile]:
  folder = Path(povwiki_dir) / "launch" / "pov-docs"
  files = sorted(folder.glob("*.md"))
  if not files:
    raise FileNotFoundError(
      f"No profiles in {folder}. Pass --povwiki-dir or set POVWIKI_DIR.")
  return {f.stem: parse_profile(f.read_text(encoding="utf-8"), f.stem)
          for f in files}
