"""Prepare a series of trials as a Harbor job, run it, and resume it."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import signal
import subprocess
import tarfile
import tempfile
from typing import Any

from scripts.terminal_bench.trials import Trial, read_trial, trial_dirs

_REPOSITORY = Path(__file__).resolve().parents[2]
_AGENT = "scripts.terminal_bench.vibe_agent:MeasuredVibe"
_POLL_SECONDS = 5.0


def build_wheel(commit: str, wheels_dir: Path) -> tuple[Path, str]:
    """Build Vibe's wheel at a commit; returns the wheel and the full commit id."""
    sha = subprocess.run(
        ["git", "rev-parse", "--verify", f"{commit}^{{commit}}"],
        cwd=_REPOSITORY,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    out = wheels_dir.resolve() / sha
    if not list(out.glob("*.whl")):
        with tempfile.TemporaryDirectory() as folder:
            # A copy of the commit: uncommitted changes must not leak in.
            archive = Path(folder) / "source.tar"
            source = Path(folder) / "source"
            subprocess.run(
                ["git", "archive", "--output", str(archive), sha],
                cwd=_REPOSITORY,
                check=True,
            )
            with tarfile.open(archive) as tar:
                tar.extractall(source, filter="data")
            subprocess.run(
                ["uv", "build", "--python", "3.12", "--wheel", "--out-dir", str(out)],
                cwd=source,
                check=True,
            )
    [wheel] = out.glob("*.whl")
    return wheel, sha


@dataclass(frozen=True)
class Series:
    name: str
    jobs_dir: Path
    tasks: list[Path]
    model: str
    thinking: str
    attempts: int
    concurrency: int
    version: str | None = None
    wheel: Path | None = None
    commit: str | None = None
    settings: dict[str, Any] = field(default_factory=dict)
    # Compose overlay that mounts the account's sign-in; None for an API key.
    account_overlay: Path | None = None

    def job_config(self) -> dict[str, Any]:
        options: dict[str, Any] = {"thinking": self.thinking}
        if self.wheel is not None:
            options |= {"wheel": str(self.wheel.resolve()), "commit": self.commit}
        else:
            options["version"] = self.version
        if self.settings:
            options["settings"] = self.settings
        config: dict[str, Any] = {
            "job_name": self.name,
            "jobs_dir": str(self.jobs_dir.resolve()),
            "n_attempts": self.attempts,
            "n_concurrent_trials": self.concurrency,
            "agents": [
                {"import_path": _AGENT, "model_name": self.model, "kwargs": options}
            ],
            "tasks": [{"path": str(path)} for path in self.tasks],
        }
        if self.account_overlay is not None:
            options["account"] = True
            # In the job rather than on the command line: "job resume" has no
            # --skip-credential-checks.
            config["skip_credential_checks"] = True
            config["environment"] = {
                "extra_docker_compose": [str(self.account_overlay.resolve())]
            }
        return config


def set_aside_infrastructure_failures(job_dir: Path) -> list[Trial]:
    """Move trials that measured nothing out of the job, so that it reruns them.

    They are kept next to the job: Harbor's own filter deletes them, and goes by
    exception type, which also covers runs Vibe ended by itself.
    """
    kept = job_dir.with_name(f"{job_dir.name}.set-aside")
    moved = []
    for path in list(trial_dirs(job_dir)):
        trial = read_trial(path)
        if not trial.counts:
            kept.mkdir(exist_ok=True)
            path.rename(kept / path.name)
            moved.append(trial)
    return moved


def run_series(
    config_file: Path, harbor: str = "harbor", poll_seconds: float = _POLL_SECONDS
) -> Trial | None:
    """Start the job, or resume it when it exists.

    Returns the trial that stopped the series, when one met a cause that every
    later trial would meet too, such as a used-up quota.
    """
    config = json.loads(config_file.read_text(encoding="utf-8"))
    job_dir = Path(config["jobs_dir"]) / config["job_name"]
    if (job_dir / "config.json").is_file():
        set_aside_infrastructure_failures(job_dir)
        command = [harbor, "job", "resume", "--job-path", str(job_dir)]
    else:
        command = [harbor, "run", "--config", str(config_file)]
    python_path = os.pathsep.join(
        filter(None, [str(_REPOSITORY), os.environ.get("PYTHONPATH")])
    )
    # In its own session, so that Ctrl-C reaches it once, through _stop: a second
    # interrupt would cut its cleanup short.
    process = subprocess.Popen(
        command, env={**os.environ, "PYTHONPATH": python_path}, start_new_session=True
    )
    seen: set[Path] = set()
    try:
        while True:
            try:
                code = process.wait(timeout=poll_seconds)
            except subprocess.TimeoutExpired:
                code = None
            if blocker := _new_blocker(job_dir, seen):
                return blocker
            if code is not None:
                if code != 0:
                    raise subprocess.CalledProcessError(code, command)
                return None
    finally:
        _stop(process)


def _new_blocker(job_dir: Path, seen: set[Path]) -> Trial | None:
    for path in trial_dirs(job_dir):
        if path in seen:
            continue
        # A result being written is not readable yet: look again next time.
        trial = read_trial(path)
        if trial.cause == "unreadable_result":
            continue
        seen.add(path)
        if trial.blocks_series:
            return trial
    return None


def _stop(process: subprocess.Popen[bytes]) -> None:
    """Interrupt Harbor and let it remove its containers."""
    if process.poll() is None:
        process.send_signal(signal.SIGINT)
        process.wait()
