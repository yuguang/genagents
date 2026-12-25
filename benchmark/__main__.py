"""python -m benchmark {list,run,generate} --help"""
import argparse
import datetime
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from benchmark.profiles import DEFAULT_POVWIKI_DIR, load_profiles
from benchmark.questions import (
  BUILT_IN, generate_question, load_questions, pick_heldout, save_questions)

RUNS = Path(__file__).resolve().parent.parent / "benchmark_runs"


def choose(items, person_of, args):
  """Applies --people, then draws --limit at random with the seed."""
  if args.people:
    unknown = set(args.people) - {person_of(i) for i in items}
    if unknown:
      sys.exit(f"Nothing to use for: {', '.join(sorted(unknown))}")
    items = [i for i in items if person_of(i) in args.people]
  if args.limit is not None and args.limit < len(items):
    items = random.Random(args.seed).sample(items, args.limit)
  return items


def cmd_list(args):
  profiles = load_profiles(args.povwiki_dir)
  views = sorted(len(p.views) for p in profiles.values())
  able = sum(pick_heldout(p, args.since, args.seed) is not None
             for p in profiles.values())
  print(f"{len(profiles)} profiles, {sum(views)} views "
        f"({views[0]} to {views[-1]}, median {views[len(views) // 2]})")
  for name in BUILT_IN:
    questions, missing = load_questions(name, args.povwiki_dir, profiles)
    task = "choice, open" if questions[0].opposite else "open"
    left_out = f"; no profile for {', '.join(missing)}" if missing else ""
    print(f"{name}: {len(questions)} questions ({task}){left_out}")
  print(f"generate: {able} profiles have an act since {args.since} to ask about")


def cmd_generate(args):
  profiles = load_profiles(args.povwiki_dir)
  able = [p for p in profiles.values()
          if pick_heldout(p, args.since, args.seed) is not None]
  chosen = choose(able, lambda p: p.slug, args)

  def write(profile):
    try:
      return generate_question(profile, args.since, args.seed, args.model)
    except Exception as error:
      print(f"{profile.slug}: {error}", file=sys.stderr)

  with ThreadPoolExecutor(max_workers=args.threads) as pool:
    questions = [q for q in pool.map(write, chosen) if q]
  if not questions:
    sys.exit("No questions written.")
  save_questions(questions, args.out)
  print(f"{len(questions)} of {len(chosen)} questions written to {args.out}")


def cmd_run(args):
  from benchmark.run import run
  from benchmark.scoring import format_report, score
  profiles = load_profiles(args.povwiki_dir)
  questions, missing = load_questions(args.questions, args.povwiki_dir, profiles)
  if missing:
    print(f"Left out, no profile: {', '.join(missing)}")
  if args.task == "choice":
    questions = [q for q in questions if q.opposite]
  questions = choose(questions, lambda q: q.person, args)
  if not questions:
    sys.exit(f"{args.questions} has no questions for the {args.task} task.")

  calls = len(questions) * len(args.arms) * (2 if args.task == "open" else 1)
  print(f"{len(questions)} questions x {len(args.arms)} arms: "
        f"up to {calls} model calls, plus embeddings")
  if args.dry_run:
    return
  config = {"task": args.task, "questions": args.questions, "arms": args.arms,
            "model": args.model, "seed": args.seed,
            "judge_model": args.judge_model if args.task == "open" else None}
  name = Path(args.questions).stem
  out = Path(args.out or RUNS / f"{name}-{args.task}-{args.model}")
  try:
    rows = run(config, questions, profiles, out, RUNS / "embeddings",
               args.threads)
  except ValueError as error:
    sys.exit(str(error))
  report = score(rows)
  text = format_report(report, config)
  (out / "report.json").write_text(json.dumps(report, indent=2))
  (out / "report.md").write_text(text + "\n")
  print(f"\n{text}\n\nSaved in {out}")
  if not report["arms"]:
    sys.exit(1)


def main():
  common = argparse.ArgumentParser(add_help=False)
  common.add_argument("--povwiki-dir", default=DEFAULT_POVWIKI_DIR,
                      help="povwiki checkout (default: %(default)s)")
  common.add_argument("--seed", type=int, default=0)
  since = argparse.ArgumentParser(add_help=False)
  since.add_argument("--since", type=datetime.date.fromisoformat,
                     default=datetime.date(2026, 7, 1),
                     help="oldest act to ask about; keep it after the tested "
                          "model's training cutoff (default: %(default)s)")
  draw = argparse.ArgumentParser(add_help=False)
  draw.add_argument("--people", nargs="+", metavar="SLUG",
                    help="only these profiles, e.g. sam-altman")
  draw.add_argument("--limit", type=int, help="draw this many at random")
  draw.add_argument("--threads", type=int, default=8)

  parser = argparse.ArgumentParser(prog="python -m benchmark", description=
                                   "Benchmark genagents on POV Wiki profiles.")
  commands = parser.add_subparsers(dest="command", required=True)
  p = commands.add_parser("list", parents=[common, since],
                          help="show profiles and question sets (no API calls)")
  p.set_defaults(func=cmd_list)

  p = commands.add_parser("generate", parents=[common, since, draw],
                          help="write questions for any profiles")
  p.add_argument("--model", default="gpt-4o", help="question writer")
  p.add_argument("--out", default=str(RUNS / "questions" / "generated.json"))
  p.set_defaults(func=cmd_generate)

  p = commands.add_parser("run", parents=[common, draw],
                          help="ask the questions and score the answers")
  p.add_argument("--questions", default="round26",
                 help="round25, round26 or a file from `generate`")
  p.add_argument("--task", choices=("choice", "open"), default="open",
                 help="open: answer freely, graded by a judge model; choice: "
                      "pick between two options (check the blind arm first)")
  p.add_argument("--arms", nargs="+", choices=("blind", "name", "profile", "full"),
                 default=["blind", "name", "profile", "full"])
  p.add_argument("--model", default="gpt-4o-mini", help="model behind the agents")
  p.add_argument("--judge-model", default="gpt-4o", help="grades the open task")
  p.add_argument("--out", help="run folder; an unfinished run there resumes")
  p.add_argument("--dry-run", action="store_true", help="count calls and stop")
  p.set_defaults(func=cmd_run)

  args = parser.parse_args()
  args.func(args)


if __name__ == "__main__":
  main()
