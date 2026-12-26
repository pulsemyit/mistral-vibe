"""Measure Vibe on Terminal-Bench (``uv run python -m scripts.terminal_bench ...``).

    build <commit>             build the wheel of a commit
    prepare <name> ...         write the Harbor job of a series of trials
    run <job file>             start the series, or resume it
    report <job dir>           summarize a series; --output writes one file per trial
    compare <dir a> <dir b>    compare two series on the tasks both measured
    answers <job dir>          check what the final answers of a quality series say
    blind-export <a> <b>       write the answers of two quality series, side by side
    blind-read <dir>           read the judge's choices
    draw                       draw the task lists again

See README.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from scripts.terminal_bench import blind
from scripts.terminal_bench.account import compose_overlay
from scripts.terminal_bench.answers import answers_table
from scripts.terminal_bench.report import compare, summary
from scripts.terminal_bench.series import Series, build_wheel, run_series
from scripts.terminal_bench.settings import parse_settings
from scripts.terminal_bench.task_lists import draw, eligible_tasks, resolve_tasks
from scripts.terminal_bench.trials import read_trials

_EXIT_STOPPED = 3


def _build(args: argparse.Namespace) -> int:
    wheel, commit = build_wheel(args.commit, args.wheels_dir)
    print(f"--wheel {wheel} --commit {commit}")
    return 0


def _prepare(args: argparse.Namespace) -> int:
    if args.wheel is not None and args.commit is None:
        raise ValueError("--wheel needs --commit, the commit it was built from")
    if args.wheel is None and args.commit is not None:
        raise ValueError("--commit needs --wheel; build it with the build command")
    if args.wheel is not None and not args.wheel.is_file():
        raise FileNotFoundError(f"No wheel {args.wheel}")
    overlay, overlay_text = None, ""
    if args.account_volume is not None:
        if args.concurrency > 1:
            raise ValueError(
                "--account-volume needs --concurrency 1: Vibe renews the sign-in as "
                "it runs, and two trials would invalidate each other's"
            )
        overlay = args.jobs_dir / f"{args.name}.compose.json"
        overlay_text = json.dumps(compose_overlay(args.account_volume), indent=2)
    series = Series(
        name=args.name,
        jobs_dir=args.jobs_dir,
        tasks=resolve_tasks(args.tasks, args.tasks_dir),
        model=args.model,
        thinking=args.thinking,
        attempts=args.attempts,
        concurrency=args.concurrency,
        version=args.version,
        wheel=args.wheel,
        commit=args.commit,
        settings=parse_settings(args.settings),
        account_overlay=overlay,
    )
    args.jobs_dir.mkdir(parents=True, exist_ok=True)
    path = args.jobs_dir / f"{args.name}.json"
    # Never replaced: a series started from it must resume with the same settings.
    with path.open("x", encoding="utf-8") as file:
        file.write(json.dumps(series.job_config(), indent=2) + "\n")
    if overlay is not None:
        overlay.write_text(overlay_text + "\n", encoding="utf-8")
    print(path)
    return 0


def _run(args: argparse.Namespace) -> int:
    blocker = run_series(args.job_file, harbor=args.harbor)
    if blocker is None:
        return 0
    print(
        f"Series stopped at {blocker.trial}: {blocker.cause}. "
        "Run the same command again to resume it.\n"
        f"{blocker.message or ''}",
        file=sys.stderr,
    )
    return _EXIT_STOPPED


def _report(args: argparse.Namespace) -> int:
    trials = read_trials(args.job_dir)
    if args.output is not None:
        args.output.mkdir(parents=True, exist_ok=True)
        for trial in trials:
            path = args.output / f"{trial.trial}.json"
            path.write_text(trial.to_json(), encoding="utf-8")
    print(summary(trials))
    return 0


def _compare(args: argparse.Namespace) -> int:
    print(compare(read_trials(args.a), read_trials(args.b)).text)
    return 0


def _answers(args: argparse.Namespace) -> int:
    print(answers_table(args.job_dir))
    return 0


def _blind_export(args: argparse.Namespace) -> int:
    print(blind.export(args.a, args.b, args.output, args.seed))
    return 0


def _blind_read(args: argparse.Namespace) -> int:
    print(blind.read(args.dir))
    return 0


def _draw(args: argparse.Namespace) -> int:
    lists = draw(eligible_tasks(args.tasks_dir), args.seed)
    print(json.dumps({"seed": args.seed, **lists}, indent=2))
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.terminal_bench",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(required=True)

    build = commands.add_parser("build")
    build.add_argument("commit")
    build.add_argument("--wheels-dir", type=Path, default=Path("jobs/wheels"))
    build.set_defaults(handler=_build)

    prepare = commands.add_parser("prepare")
    prepare.add_argument("name")
    prepare.add_argument(
        "--tasks-dir", type=Path, help="Terminal-Bench tasks; not needed for quality"
    )
    prepare.add_argument(
        "--tasks",
        default="pilot",
        help="pilot, quick, quality, or comma-separated task names",
    )
    source = prepare.add_mutually_exclusive_group(required=True)
    source.add_argument("--version", help="published version of mistral-vibe")
    source.add_argument("--wheel", type=Path, help="wheel printed by build")
    prepare.add_argument("--commit", help="commit the wheel was built from")
    prepare.add_argument("--model", default="mistral/mistral-5-0-nano")
    prepare.add_argument("--thinking", default="max")
    prepare.add_argument("--attempts", type=int, default=1)
    prepare.add_argument("--concurrency", type=int, default=1)
    prepare.add_argument(
        "--set",
        dest="settings",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Vibe setting, as a line of config.toml; can be repeated",
    )
    prepare.add_argument(
        "--account-volume",
        help="Docker volume holding a Vibe sign-in, used instead of an API key",
    )
    prepare.add_argument("--jobs-dir", type=Path, default=Path("jobs"))
    prepare.set_defaults(handler=_prepare)

    run = commands.add_parser("run")
    run.add_argument("job_file", type=Path)
    run.add_argument("--harbor", default="harbor", help="harbor executable")
    run.set_defaults(handler=_run)

    report = commands.add_parser("report")
    report.add_argument("job_dir", type=Path)
    report.add_argument("--output", type=Path, help="folder for one JSON per trial")
    report.set_defaults(handler=_report)

    comparison = commands.add_parser("compare")
    comparison.add_argument("a", type=Path)
    comparison.add_argument("b", type=Path)
    comparison.set_defaults(handler=_compare)

    answers = commands.add_parser("answers")
    answers.add_argument("job_dir", type=Path)
    answers.set_defaults(handler=_answers)

    blind_export = commands.add_parser("blind-export")
    blind_export.add_argument("a", type=Path)
    blind_export.add_argument("b", type=Path)
    blind_export.add_argument("--output", type=Path, required=True)
    blind_export.add_argument("--seed", type=int, required=True)
    blind_export.set_defaults(handler=_blind_export)

    blind_read = commands.add_parser("blind-read")
    blind_read.add_argument("dir", type=Path)
    blind_read.set_defaults(handler=_blind_read)

    drawing = commands.add_parser("draw")
    drawing.add_argument("--tasks-dir", type=Path, required=True)
    drawing.add_argument("--seed", type=int, required=True)
    drawing.set_defaults(handler=_draw)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return args.handler(args)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
