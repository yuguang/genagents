"""python -m benchmark {list,run,generate} --help"""
import argparse
import datetime
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from benchmark.meter import AGENT_MODEL, JUDGE_MODEL
from benchmark.profiles import DEFAULT_POVWIKI_DIR, load_profiles
from benchmark.questions import (
  BUILT_IN, generate_question, load_questions, pick_heldout, question_from_text,
  save_questions)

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


def cmd_from_texts(args):
  """One question a text, in a random order, until --limit are usable."""
  profile = load_profiles(args.povwiki_dir)[args.person]
  texts = json.loads(Path(args.texts).read_text(encoding="utf-8"))
  random.Random(args.seed).shuffle(texts)

  def write(item):
    try:
      return question_from_text(profile, item, args.model)
    except Exception as error:
      print(f"{item['id']}: {error}", file=sys.stderr)

  questions, tried = [], 0
  with ThreadPoolExecutor(max_workers=args.threads) as pool:
    while tried < len(texts) and len(questions) < args.limit:
      batch = texts[tried:tried + args.limit - len(questions)]
      questions += [q for q in pool.map(write, batch) if q]
      tried += len(batch)
  save_questions(questions, args.out)
  print(f"{len(questions)} questions from {tried} of {len(texts)} texts, "
        f"written to {args.out}")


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


def cmd_write(args):
  from benchmark.meter import OverLimit, metered
  from benchmark.passages import write_questions
  out = Path(args.out)
  if out.exists():
    sys.exit(f"{out} exists; a question set is written once")
  known = [f"{q['question']} {q['truth']}" for file in args.known
           for q in json.loads(Path(file).read_text(encoding="utf-8"))]
  with metered(args.max_usd) as meter:
    try:
      drawn, kept, dropped = write_questions(
        args.name, json.loads(Path(args.texts).read_text(encoding="utf-8")),
        args.count, known, args.model, args.threads, args.seed)
    except (OverLimit, ValueError, RuntimeError) as error:
      sys.exit(f"{error}")
    finally:
      out.with_suffix(".spend.json").write_text(
        json.dumps({"usd": meter.spent + meter.held}))
  out.write_text(json.dumps(drawn, ensure_ascii=False, indent=1))
  print(f"{len(drawn)} of {len(kept)} questions, {len({q['url'] for q in drawn})}"
        f" texts, dropped {dropped}, ${meter.spent:.4f}")


# Options that mean something only with --retrieval-arms.
RETRIEVAL_ONLY = ("index_only", "yes", "dry_run", "name_average",
                  "coverage_from", "service_llm", "service_embedding")


def check_compare(args):
  given = lambda name: getattr(args, name) not in (None, False)
  option = lambda name: "--" + name.replace("_", "-")
  if args.documents:
    for name in ("retrieval_arms", "coverage_only", "skip_coverage", "name_arm",
                 "dry_run", "coverage_from"):
      if given(name):
        args.parser.error(f"{option(name)} can't be used with --documents")
    if len(args.page) > 1:
      args.parser.error("--documents takes exactly one --page")
    needed = [] if args.index_only else ["questions", "out", "max_usd"]
  elif args.max_chars is not None:
    args.parser.error("--max-chars needs --documents")
  elif not args.retrieval_arms:
    for name in RETRIEVAL_ONLY:
      if given(name):
        args.parser.error(f"{option(name)} needs --retrieval-arms")
    needed = ["questions", "out", "max_usd"]
  else:
    if len(args.page) > 1:
      args.parser.error("--retrieval-arms takes exactly one --page")
    for name in ("coverage_only", "skip_coverage", "name_arm"):
      if given(name):
        args.parser.error(f"{option(name)} can't be used with --retrieval-arms")
    if args.index_only and args.dry_run:
      args.parser.error("--index-only and --dry-run exclude each other")
    if args.yes and not args.index_only:
      args.parser.error("--yes needs --index-only")
    needed = ([] if args.index_only else ["questions"] if args.dry_run
              else ["questions", "out", "max_usd"])
  missing = [option(n) for n in needed if getattr(args, n) is None]
  if missing:
    args.parser.error("the following arguments are required: "
                      + ", ".join(missing))


def cmd_retrieval(args, pages):
  from benchmark import retrieval
  if args.index_only:
    status = retrieval.index(pages, args.person, yes=args.yes)
    print(json.dumps(status, indent=2))
    return
  questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
  options = {"grades": args.grades, "threads": args.threads,
             "judge_model": args.judge_model,
             "coverage_from": args.coverage_from and Path(args.coverage_from),
             "service_llm": args.service_llm or retrieval.SERVICE_LLM,
             "service_embedding":
               args.service_embedding or retrieval.SERVICE_EMBEDDING}
  if args.dry_run:
    from benchmark.estimate import estimate, format_estimate
    print(format_estimate(estimate(pages, args.person, questions,
                                   RUNS / "embeddings", **options)))
    return
  report = retrieval.compare_retrieval(
    pages, args.person, questions, Path(args.out), RUNS / "embeddings",
    limit_usd=args.max_usd, name_average=args.name_average, **options)
  print(json.dumps(report, indent=2))


def cmd_documents(args, pages):
  from benchmark import documents, retrieval
  if args.index_only:
    status = documents.index(pages, args.person, args.documents, yes=args.yes)
    print(json.dumps(status, indent=2))
    return
  report = documents.compare_documents(
    pages, args.person, args.documents,
    json.loads(Path(args.questions).read_text(encoding="utf-8")),
    Path(args.out), limit_usd=args.max_usd, judge_model=args.judge_model,
    max_chars=args.max_chars or documents.MAX_CHARS, grades=args.grades,
    threads=args.threads, name_average=args.name_average,
    service_llm=args.service_llm or retrieval.SERVICE_LLM,
    service_embedding=args.service_embedding or retrieval.SERVICE_EMBEDDING)
  print(json.dumps(report, indent=2))


def cmd_compare(args):
  from benchmark.compare import compare
  from benchmark.meter import OverLimit
  from genagents.modules.profile_qa import ProfileQAError
  check_compare(args)
  pages = dict(p.split("=", 1) for p in args.page)
  if len(pages) != len(args.page):
    sys.exit("Each --page needs its own label.")
  try:
    if args.documents:
      return cmd_documents(args, pages)
    if args.retrieval_arms:
      return cmd_retrieval(args, pages)
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    report = compare(pages, args.person, questions, Path(args.out),
                     RUNS / "embeddings", limit_usd=args.max_usd,
                     coverage_only=args.coverage_only,
                     skip_coverage=args.skip_coverage, name_arm=args.name_arm,
                     judge_model=args.judge_model, grades=args.grades, threads=args.threads)
  except (OverLimit, ValueError, ProfileQAError) as error:
    sys.exit(f"{error}")
  print(json.dumps(report, indent=2))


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

  p = commands.add_parser("from-texts", parents=[common],
                          help="write many questions on one person from their "
                               "original texts, without using the profile")
  p.add_argument("--person", required=True, metavar="SLUG")
  p.add_argument("--texts", required=True,
                 help="JSON list of {id, date, text}, one entry an occasion")
  p.add_argument("--limit", type=int, default=110)
  p.add_argument("--threads", type=int, default=8)
  p.add_argument("--model", default="gpt-4o", help="question writer")
  p.add_argument("--out", required=True)
  p.set_defaults(func=cmd_from_texts)

  p = commands.add_parser("run", parents=[common, draw],
                          help="ask the questions and score the answers")
  p.add_argument("--questions", default="round26",
                 help="round25, round26 or a file from `generate`")
  p.add_argument("--task", choices=("choice", "open"), default="open",
                 help="open: answer freely, graded by a judge model; choice: "
                      "pick between two options (check the blind arm first)")
  p.add_argument("--arms", nargs="+", choices=("blind", "name", "profile", "full"),
                 default=["blind", "name", "profile", "full"])
  p.add_argument("--model", default=AGENT_MODEL, help="model behind the agents")
  p.add_argument("--judge-model", default=JUDGE_MODEL, help="grades the open task")
  p.add_argument("--out", help="run folder; an unfinished run there resumes")
  p.add_argument("--dry-run", action="store_true", help="count calls and stop")
  p.set_defaults(func=cmd_run)

  p = commands.add_parser("write", help="write several questions a passage from "
                          "a person's original texts, without using a page")
  p.add_argument("--name", required=True, help="the person's name")
  p.add_argument("--texts", required=True,
                 help="JSON list of {url, title, date, text}")
  p.add_argument("--known", nargs="*", default=[],
                 help="question files whose questions may not come again")
  p.add_argument("--count", type=int, required=True)
  p.add_argument("--max-usd", type=float, required=True)
  p.add_argument("--model", default="gpt-4o")
  p.add_argument("--threads", type=int, default=8)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--out", required=True)
  p.set_defaults(func=cmd_write)

  p = commands.add_parser("compare", help="compare versions of one person's "
                          "page on the same questions; the first is the baseline")
  p.add_argument("--person", required=True, metavar="SLUG")
  p.add_argument("--page", action="append", required=True, metavar="LABEL=FILE")
  p.add_argument("--questions", help="JSON list of {id, question, truth, url}")
  p.add_argument("--out", help="run folder; a stopped run resumes")
  p.add_argument("--max-usd", type=float,
                 help="no call is sent that could pass this")
  p.add_argument("--coverage-only", action="store_true",
                 help="only ask which answers the pages hold")
  p.add_argument("--skip-coverage", action="store_true",
                 help="only answer and grade")
  p.add_argument("--name-arm", action="store_true",
                 help="also answer with no page")
  p.add_argument("--judge-model", default=JUDGE_MODEL,
                 help="grades the answers (default: %(default)s)")
  p.add_argument("--grades", type=int, default=5)
  p.add_argument("--threads", type=int, default=12)
  r = p.add_argument_group(
    "retrieval arms", "one page; today's search at 120 and 10 views, HippoRAG "
    "at 10 from the service at HIPPORAG_URL, and no page")
  r.add_argument("--retrieval-arms", action="store_true")
  r.add_argument("--index-only", action="store_true",
                 help="send the page's views to the service and stop")
  r.add_argument("--yes", action="store_true", help="agree to send them")
  r.add_argument("--dry-run", action="store_true",
                 help="print calls and estimated cost; send nothing")
  r.add_argument("--name-average", type=float, metavar="PERCENT",
                 help="name-only accuracy to report each arm's gain over")
  r.add_argument("--coverage-from", metavar="RUN_DIR",
                 help="reuse coverage.jsonl of a run of this page and questions")
  r.add_argument("--service-llm", help="the model the service runs, as you "
                 "state it (default: gpt-4o-mini)")
  r.add_argument("--service-embedding", help="its embedding model, as you "
                 "state it (default: text-embedding-3-small)")
  d = p.add_argument_group(
    "documents", "one page and one arm: HippoRAG over a saved file of "
    "documents. Also takes --index-only, --yes, --name-average, --service-llm "
    "and --service-embedding")
  d.add_argument("--documents", metavar="FILE",
                 help="JSON list of {id, text, metadata: {type}}")
  d.add_argument("--max-chars", type=int,
                 help="text an answer may see, best first (default: 20000)")
  p.set_defaults(func=cmd_compare, parser=p)

  args = parser.parse_args()
  args.func(args)


if __name__ == "__main__":
  main()
