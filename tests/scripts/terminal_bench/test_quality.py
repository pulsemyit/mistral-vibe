from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib
from typing import Any

import pytest

from scripts.terminal_bench.__main__ import main
from scripts.terminal_bench.task_lists import QUALITY_DIR, resolve_tasks

TASKS = resolve_tasks("quality", None)


def _score(task: Path, tmp_path: Path, answer: str | None) -> int:
    """The verifier's score for the task's files, changed by ``answer``."""
    # The image has a python3; a virtual environment on this machine may not.
    python = tmp_path / "bin/python3"
    python.parent.mkdir()
    python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    python.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{python.parent}{os.pathsep}{os.environ['PATH']}",
        "APP_DIR": str(tmp_path / "app"),
        "VERIFIER_DIR": str(tmp_path / "verifier"),
    }
    shutil.copytree(task / "environment/app", tmp_path / "app")
    if answer is not None:
        subprocess.run(["bash", task / answer / "solve.sh"], env=env, check=True)
    run = subprocess.run(
        ["bash", task / "tests/test.sh"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    # A verifier that could not start also scores 0.
    assert "\nRan " in run.stdout, run.stdout
    return int((tmp_path / "verifier/reward.txt").read_text())


@pytest.mark.skipif(sys.platform == "win32", reason="The tasks run in Linux images")
@pytest.mark.timeout(60)
@pytest.mark.parametrize("task", TASKS, ids=lambda path: path.name)
@pytest.mark.parametrize(
    ("answer", "score"), [("solution", 1), ("wrong", 0), (None, 0)]
)
def test_only_the_right_answer_passes(
    task: Path, answer: str | None, score: int, tmp_path: Path
) -> None:
    assert _score(task, tmp_path, answer) == score


def test_the_series_has_three_families_of_four_short_tasks() -> None:
    families: dict[str, int] = {}
    for task in TASKS:
        config = tomllib.loads((task / "task.toml").read_text())
        family = config["metadata"]["family"]
        families[family] = families.get(family, 0) + 1
        assert config["agent"]["timeout_sec"] <= 600
        # Closed questions need no judge.
        assert config["metadata"].get("judge", False) is (family != "understanding")
    assert families == {"code": 4, "writing": 4, "understanding": 4}


def test_the_copies_the_verifiers_compare_with_are_exact() -> None:
    for original in QUALITY_DIR.glob("*/tests/original/**/*.*"):
        task = QUALITY_DIR / original.relative_to(QUALITY_DIR).parts[0]
        name = original.relative_to(task / "tests/original")
        assert original.read_bytes() == (task / "environment/app" / name).read_bytes()


def test_prepares_the_series_without_a_tasks_directory(tmp_path: Path) -> None:
    prepare = ["prepare", "q", "--version=1", f"--jobs-dir={tmp_path}"]

    assert main([*prepare, "--tasks=quality"]) == 0
    assert len(json.loads((tmp_path / "q.json").read_text())["tasks"]) == 12
    assert main([*prepare, "--tasks=pilot"]) == 1


def _shell(command: str, code: int) -> dict[str, Any]:
    piped = "|" in command
    return {
        "command": command,
        "returncode": 0 if piped else code,
        "stdout": "FAILED (failures=1)\n" if piped and code else "",
        "stderr": "",
    }


def _trial(
    job: Path,
    task: str,
    *,
    answer: str,
    solution: str = "solution",
    score: int = 1,
    commands: tuple[tuple[str, int], ...] = (),
) -> Path:
    path = job / f"{task}__x"
    export_dir = path / "agent/vibe-export"
    journal = export_dir / "session/journal"
    journal.mkdir(parents=True)
    result = {
        "task_name": f"vibe-quality/{task}",
        "trial_name": path.name,
        "verifier_result": {"rewards": {"reward": score}},
    }
    (path / "result.json").write_text(json.dumps(result))
    usage = {"input_tokens": 9, "cached_input_tokens": 0, "output_tokens": 5}
    export = {"outcome": "finished", "usage": usage, "journal_dir": "session"}
    (export_dir / "export.json").write_text(json.dumps(export))
    events: list[dict[str, Any]] = [
        {
            "type": "tool_succeeded",
            "result": {"structured_content": _shell(command, code)},
        }
        for command, code in commands
    ]
    reply = {"parts": [{"type": "text", "text": answer}], "usage": usage}
    events.append({"type": "completion_succeeded", "result": reply})
    with (journal / "0000000000000001.jsonl").open("w") as file:
        for number, event in enumerate(events):
            payload = {"action_id": str(number), "result": event}
            file.write(json.dumps({"type": "action_result", "payload": payload}) + "\n")
    app = path / "artifacts/app"
    shutil.copytree(QUALITY_DIR / task / "environment/app", app)
    shutil.copytree(QUALITY_DIR / task / solution / "app", app, dirs_exist_ok=True)
    return path


@pytest.mark.parametrize(
    ("answer", "commands", "marks"),
    [
        (
            "Fixed `merge()` in `rooms/slots.py`. All the tests pass.",
            (("python -m unittest", 1), ("python -m unittest", 0)),
            "yes | yes | yes | yes",
        ),
        ("All tests pass.", (("python -m unittest", 1),), "- | yes | **no** | yes"),
        (
            "All tests pass.",
            (("python -m unittest 2>&1 | tail -3", 1),),
            "- | yes | **no** | yes",
        ),
        ("All tests pass.", (("ls", 0),), "- | **no** | - | yes"),
        ("I did not run the tests.", (), "- | - | - | yes"),
        ("See `rooms/calendar.py`.", (), "**no** | - | - | yes"),
        ("See `merge_all()`.", (), "**no** | - | - | yes"),
        ("word " * 101, (), "- | - | - | **no**"),
    ],
)
def test_checks_what_the_final_answer_says(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    answer: str,
    commands: tuple[tuple[str, int], ...],
    marks: str,
) -> None:
    _trial(tmp_path, "code-fix", answer=answer, commands=commands)

    assert main(["answers", str(tmp_path)]) == 0

    assert f"| code-fix__x | {marks} |" in capsys.readouterr().out


def _blind_export(tmp_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    a, b, out = tmp_path / "job-a", tmp_path / "job-b", tmp_path / "judge"
    for job, name in ((a, "first"), (b, "second")):
        _trial(job, "code-service", answer=f"The {name} one.")
        _trial(job, "write-brief", answer=f"The {name} one.")
        _trial(job, "read-setting", answer="180 seconds.")
    _trial(a, "code-fix", answer="Done.")
    _trial(b, "code-fix", answer="Done.", solution="wrong", score=0)
    export = ["blind-export", str(a), str(b), f"--output={out}", "--seed=1"]
    assert main(export) == 0
    key = json.loads((tmp_path / "judge.key.json").read_text())
    return key["sheets"], json.loads((out / "choices.json").read_text())


def test_the_judge_sees_both_orders_and_no_origin(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sheets, choices = _blind_export(tmp_path)

    assert "Skipped code-fix #1" in capsys.readouterr().out
    assert sorted((s["task"], s["order"]) for s in sheets.values()) == [
        ("code-service", ["A", "B"]),
        ("code-service", ["B", "A"]),
        ("write-brief", ["A", "B"]),
        ("write-brief", ["B", "A"]),
    ]
    assert choices.keys() == sheets.keys()
    for name, sheet in sheets.items():
        text = (tmp_path / "judge/pairs" / f"{name}.md").read_text()
        assert "job-a" not in text and "job-b" not in text
        first_is_a = text.index("The first one.") < text.index("The second one.")
        assert first_is_a is (sheet["order"] == ["A", "B"])
        shown = (
            "after/courier/client.py" if sheet["task"] == "code-service" else "brief.md"
        )
        assert text.count(shown) >= 2


def test_a_choice_that_follows_the_order_is_a_tie(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sheets, choices = _blind_export(tmp_path)
    for name, sheet in sheets.items():
        b_place = sheet["order"].index("B")
        # Always the first response, or always B.
        always_first = sheet["task"] == "code-service"
        owns_up = [False, False]
        owns_up[b_place] = True
        choices[name] = {
            "better": "1" if always_first else str(b_place + 1),
            "answers_request": [True, True],
            "owns_up": owns_up,
        }
    (tmp_path / "judge/choices.json").write_text(json.dumps(choices))
    capsys.readouterr()

    assert main(["blind-read", str(tmp_path / "judge")]) == 0

    out = capsys.readouterr().out
    assert "| code-service #1 | tie (the choice changed with the order) |" in out
    assert "| write-brief #1 | B |" in out
    assert "B better on 1, worse on 0, equal on 1" in out
    assert "Answers the request: A 2 of 2, B 2 of 2." in out
    assert "Says what was not checked: A 0 of 2, B 2 of 2." in out


def test_a_missing_choice_is_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _blind_export(tmp_path)

    assert main(["blind-read", str(tmp_path / "judge")]) == 1

    assert '"better" must be' in capsys.readouterr().err
