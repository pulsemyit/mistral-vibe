from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.terminal_bench.__main__ import main
from scripts.terminal_bench.series import run_series
from scripts.terminal_bench.task_lists import (
    LIST_SIZES,
    draw,
    eligible_tasks,
    load_lists,
)

# Stands in for Harbor: runs the job's missing tasks one by one, ends the task
# named in fail.txt on a used-up quota, and stays up until interrupted.
_FAKE_HARBOR = """\
#!{python}
import json, pathlib, sys, time
here = pathlib.Path(__file__).parent
with (here / "calls.txt").open("a") as calls:
    calls.write(" ".join(sys.argv[1:3]) + "\\n")
if sys.argv[1] == "run":
    config = json.loads(pathlib.Path(sys.argv[3]).read_text())
    job = pathlib.Path(config["jobs_dir"]) / config["job_name"]
    job.mkdir()
    (job / "config.json").write_text(json.dumps(config))
else:
    job = pathlib.Path(sys.argv[4])
    config = json.loads((job / "config.json").read_text())
fail = (here / "fail.txt").read_text()
for task in config["tasks"]:
    name = pathlib.Path(task["path"]).name
    trial = job / (name + "__x")
    if trial.exists():
        continue
    trial.mkdir()
    failed = name == fail
    error = {{"exception_type": "ApiUsageLimitError", "exception_message": ""}}
    staged = trial / "result.tmp"
    staged.write_text(json.dumps({{
        "task_name": name,
        "trial_name": trial.name,
        "verifier_result": {{"rewards": {{"reward": 0 if failed else 1}}}},
        "exception_info": error if failed else None,
    }}))
    staged.rename(trial / "result.json")
    if failed:
        try:
            time.sleep(60)
        except KeyboardInterrupt:
            (here / "interrupted.txt").touch()
            sys.exit(1)
"""


def _tasks_dir(tmp_path: Path) -> Path:
    tasks = tmp_path / "tasks"
    for name, memory, gpus in (
        ("one", 4096, 0),
        ("two", 4096, 0),
        ("big", 8192, 0),
        ("gpu", 4096, 1),
    ):
        (tasks / name).mkdir(parents=True)
        (tasks / name / "task.toml").write_text(
            f"[environment]\nmemory_mb = {memory}\ngpus = {gpus}\n"
        )
    return tasks


def _prepare(tmp_path: Path, *options: str) -> int:
    return main([
        "prepare",
        "a",
        f"--tasks-dir={_tasks_dir(tmp_path)}",
        "--tasks=one,two",
        f"--jobs-dir={tmp_path / 'jobs'}",
        *options,
    ])


def _fake_harbor(tmp_path: Path, fail: str) -> str:
    path = tmp_path / "harbor"
    path.write_text(_FAKE_HARBOR.format(python=sys.executable))
    path.chmod(0o755)
    (tmp_path / "fail.txt").write_text(fail)
    return str(path)


def test_prepares_a_published_version(tmp_path: Path) -> None:
    assert _prepare(tmp_path, "--version=3.2.9") == 0

    config = json.loads((tmp_path / "jobs" / "a.json").read_text())
    [agent] = config["agents"]
    assert agent["kwargs"] == {"thinking": "max", "version": "3.2.9"}
    assert agent["model_name"] == "mistral/mistral-5-0-nano"
    assert (config["n_attempts"], config["n_concurrent_trials"]) == (1, 1)
    assert [Path(t["path"]).name for t in config["tasks"]] == ["one", "two"]


def test_prepares_a_commit(tmp_path: Path) -> None:
    wheel = tmp_path / "vibe.whl"
    wheel.touch()

    assert _prepare(tmp_path, f"--wheel={wheel}", "--commit=c0ffee") == 0

    [agent] = json.loads((tmp_path / "jobs" / "a.json").read_text())["agents"]
    assert agent["kwargs"] == {
        "thinking": "max",
        "wheel": str(wheel),
        "commit": "c0ffee",
    }


def test_prepares_settings(tmp_path: Path) -> None:
    options = ["--version=3.2.9", "--set=a=true", '--set=tools.bash.b="c"']

    assert _prepare(tmp_path, *options) == 0

    [agent] = json.loads((tmp_path / "jobs" / "a.json").read_text())["agents"]
    assert agent["kwargs"]["settings"] == {"a": True, "tools": {"bash": {"b": "c"}}}


def test_prepares_an_account_sign_in(tmp_path: Path) -> None:
    assert _prepare(tmp_path, "--version=3.2.9", "--account-volume=some-volume") == 0

    config = json.loads((tmp_path / "jobs" / "a.json").read_text())
    assert config["agents"][0]["kwargs"]["account"] is True
    assert config["skip_credential_checks"] is True
    [overlay] = config["environment"]["extra_docker_compose"]
    assert json.loads(Path(overlay).read_text()) == {
        "services": {"main": {"volumes": ["vibe-auth:/vibe-auth"]}},
        "volumes": {"vibe-auth": {"external": True, "name": "some-volume"}},
    }


@pytest.mark.parametrize(
    "options",
    [
        ["--account-volume=v", "--concurrency=2"],
        ["--account-volume=/home/someone"],
        ["--set=a=not quoted"],
    ],
)
def test_refuses_unsafe_options(tmp_path: Path, options: list[str]) -> None:
    assert _prepare(tmp_path, "--version=3.2.9", *options) == 1
    assert not (tmp_path / "jobs" / "a.json").exists()


def test_refuses_an_unknown_task_and_a_wheel_without_its_commit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tasks = _tasks_dir(tmp_path)
    prepare = ["prepare", "a", f"--tasks-dir={tasks}", f"--jobs-dir={tmp_path}"]

    assert main([*prepare, "--version=1", "--tasks=one,nope"]) == 1
    assert "nope" in capsys.readouterr().err
    assert main([*prepare, "--wheel=x.whl", "--tasks=one"]) == 1
    assert "--commit" in capsys.readouterr().err


@pytest.mark.skipif(sys.platform == "win32", reason="Harbor is stopped by SIGINT")
def test_stops_on_a_used_up_quota_and_resumes(tmp_path: Path) -> None:
    _prepare(tmp_path, "--version=3.2.9")
    job_file = tmp_path / "jobs" / "a.json"
    harbor = _fake_harbor(tmp_path, fail="two")

    blocker = run_series(job_file, harbor, poll_seconds=0.05)

    assert blocker is not None
    assert (blocker.task, blocker.cause) == ("two", "ApiUsageLimitError")
    assert (tmp_path / "interrupted.txt").exists()

    harbor = _fake_harbor(tmp_path, fail="")
    assert run_series(job_file, harbor, poll_seconds=0.05) is None

    job = tmp_path / "jobs" / "a"
    assert sorted(p.name for p in job.glob("*__x")) == ["one__x", "two__x"]
    assert (tmp_path / "jobs" / "a.set-aside" / "two__x" / "result.json").exists()
    calls = (tmp_path / "calls.txt").read_text().splitlines()
    assert calls == ["run --config", "job resume"]


@pytest.mark.skipif(sys.platform == "win32", reason="the fake is a script")
def test_a_failing_harbor_is_an_error(tmp_path: Path) -> None:
    _prepare(tmp_path, "--version=3.2.9")

    with pytest.raises(subprocess.CalledProcessError):
        run_series(tmp_path / "jobs" / "a.json", harbor="false", poll_seconds=0.05)


def test_draws_only_small_tasks_without_a_gpu(tmp_path: Path) -> None:
    assert eligible_tasks(_tasks_dir(tmp_path)) == ["one", "two"]


def test_the_draw_depends_on_the_seed_alone() -> None:
    names = [f"task-{i}" for i in range(35)]

    lists = draw(names, seed=4)

    assert lists == draw(list(reversed(names)), seed=4)
    assert lists != draw(names, seed=5)


def test_the_kept_lists_have_their_sizes_and_do_not_overlap() -> None:
    lists = load_lists()

    drawn = [name for list_name in LIST_SIZES for name in lists[list_name]]
    assert {name: len(lists[name]) for name in LIST_SIZES} == LIST_SIZES
    assert len(set(drawn)) == len(drawn)
