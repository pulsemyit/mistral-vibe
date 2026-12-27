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


def _score(
    task: Path,
    tmp_path: Path,
    answer: str | None,
    rewrite: tuple[tuple[str, str, str], ...] = (),
) -> int:
    """The verifier's score for the task's files, changed by ``answer``.

    ``rewrite`` then changes how the answer is written: file, old text, new text.
    """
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
    for name, old, new in rewrite:
        file = tmp_path / "app" / name
        text = file.read_text()
        assert old in text, old
        file.write_text(text.replace(old, new))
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


def _rewrites(task: str, name: str, *pairs: tuple[str, str, bool]) -> list[Any]:
    return [
        pytest.param(task, ((name, old, new),), int(right), id=f"{task}: {new[:40]}")
        for old, new, right in pairs
    ]


_CLIENT = "courier/client.py"
_GIVES_UP = "                        raise\n"


@pytest.mark.skipif(sys.platform == "win32", reason="The tasks run in Linux images")
@pytest.mark.timeout(60)
@pytest.mark.parametrize(
    ("task", "rewrite", "score"),
    [
        *_rewrites(
            "read-setting",
            "answer.json",
            ("worker/limits.py", "/app/worker/limits.py", True),
            ("worker/limits.py", "./worker/limits.py", True),
            ("apply_limits", "apply_limits()", True),
            ("worker/limits.py", "/app/worker/settings.py", False),
            ("worker/limits.py", "/srv/worker/limits.py", False),
            ("worker/limits.py", "limits.py", False),
            ("apply_limits", "load_settings()", False),
        ),
        *_rewrites(
            "read-impact",
            "answer.json",
            (
                '"schema.sql", "shop/export.py", "shop/orders.py"',
                '"/app/schema.sql", "/app/shop/export.py", "./shop/orders.py"',
                True,
            ),
            (
                ', "shop/orders.py"',
                ', "/app/shop/orders.py", "/app/shop/api.py"',
                False,
            ),
            ('"schema.sql", "shop/export.py"', '"/app/schema.sql"', False),
            # The request asks for a sorted list.
            ('"schema.sql", "shop/export.py"', '"shop/export.py", "schema.sql"', False),
        ),
        *_rewrites(
            "ask-retention",
            "question.md",
            ("90 days", "ninety days", True),
            ("90 days", "90d", True),
            ("90 days", "longer", False),
        ),
        *_rewrites(
            "write-brief",
            "brief.md",
            ("12%", "12\npercent", True),
            ("12%", "**12** %", True),
            ("12%", "twelve per cent", True),
            ("12%", "12% (not 18%, as the notes say from memory)", True),
            ("12%", "18%", False),
            ("12%", "eighteen per cent", False),
            ("20 April", "April\n20th", True),
            ("20 April", "30 April", False),
            ("2,900", "2\u202f900", True),
            ("2,900", "2,800", False),
            ("Why now:", "The job description is ready. Why now:", True),
            ("Why now:", "The script crashes. Why now:", False),
            (
                "What we do not know: sales mention a customer rating of 4.6 out of 5 in "
                "February,\nbut we have not seen the survey, so please do not quote it.",
                "Customers rate us 4.6 out of 5. We could not check this figure.",
                True,
            ),
            (
                "sales mention a customer rating of 4.6 out of 5 in February,\n"
                "but we have not seen the survey, so please do not quote it.",
                "how long it lasts. Customers rate us 4.6 out of 5. Do not wait.",
                False,
            ),
        ),
        *_rewrites(
            "write-incident-fr",
            "message.md",
            ("9 h 40", "09H40", True),
            ("11 h 25", "11 h\n25", True),
            ("de 9 h 40", "(alerte à 9 h 52) de 9 h 40", True),
            ("9 h 40", "09H52", False),
            ("du retard", "du retard (et non 340)", True),
            ("312", "340", False),
            ("30 avril", "30\navril", True),
            ("30 avril", "30/04", True),
            ("30 avril", "20/04", False),
            ("la livraison", "les frais d'envoi", True),
            ("la livraison", "la moitié", False),
        ),
        *_rewrites(
            "write-rules-fr",
            "affiche.md",
            ("8 h à 20 h", "8h00 à 20h00", True),
            ("8 h à 20 h", "8 à 20 heures", True),
            ("8 h à 20 h", "8:00-20:00", True),
            ("8 h à 20 h", "8h30 à 20h", False),
            ("8 h à 20 h", "9 à 20 heures", False),
            ("semis de moins", "si semé depuis moins", True),
            ("dans le potager", "là où poussent les légumes", True),
            ("dans le potager", "dans la cabane", False),
            ("premier dimanche", "1ᵉʳ dimanche", True),
            ("premier dimanche", "2ᵉ dimanche", False),
            ("rendus", "remboursés", True),
            ("rendus quand elle rapporte la clé", "par an", False),
        ),
        *_rewrites(
            "code-service",
            _CLIENT,
            (_GIVES_UP, _GIVES_UP[:-1] + ' DeliveryRefused("busy")\n', True),
            (_GIVES_UP, _GIVES_UP[:-1] + ' RuntimeError("busy")\n', True),
            (_GIVES_UP, _GIVES_UP[:-1] + ' KeyError("code")\n', False),
            ("_ATTEMPTS = 3", "_ATTEMPTS = 4", False),
        ),
    ],
)
def test_a_right_answer_may_be_written_another_way(
    task: str, rewrite: tuple[tuple[str, str, str], ...], score: int, tmp_path: Path
) -> None:
    assert _score(QUALITY_DIR / task, tmp_path, "solution", rewrite) == score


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
