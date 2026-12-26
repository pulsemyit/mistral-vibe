"""Harbor agent: Harbor's own Vibe agent, plus what a comparison needs.

It adds a run export, wheels of a commit, Vibe settings and account sign-in.
Imported by Harbor, in Harbor's environment. It changes nothing in the task the
model is given.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath
import shlex
import tomllib
from typing import TYPE_CHECKING, Any, override

from harbor.agents.installed.base import AgentAuthenticationError
from harbor.agents.installed.vibe import Vibe, VibeOptions
from harbor.models.trial.paths import EnvironmentPaths
from pydantic import Field
import toml

from scripts.terminal_bench.account import ACCOUNT_HOME, TOKENS_FILENAME, reset_script
from scripts.terminal_bench.install import install_script
from scripts.terminal_bench.logs import copyable_script
from scripts.terminal_bench.settings import merge_settings
from scripts.terminal_bench.trials import EXPORT_DIRNAME
from scripts.terminal_bench.vibe_config import without_harbor_choices

if TYPE_CHECKING:
    from harbor.environments.base import BaseEnvironment
    from harbor.models.agent.context import AgentContext


class MeasuredVibeOptions(VibeOptions):
    wheel: str | None = Field(
        default=None, description="Local wheel to install instead of a release."
    )
    commit: str | None = Field(
        default=None, description="Commit the wheel was built from, for the report."
    )
    settings: dict[str, Any] = Field(
        default_factory=dict, description="Settings added to Vibe's config.toml."
    )
    account: bool = Field(
        default=False,
        description="Use the sign-in mounted at /vibe-auth instead of an API key.",
    )


class MeasuredVibe(Vibe):
    options_model = MeasuredVibeOptions
    # Harbor narrows it the same way in each of its agents.
    options: MeasuredVibeOptions  # pyright: ignore[reportIncompatibleVariableOverride]

    @classmethod
    @override
    def check_model_credentials(
        cls, connection: Any, *, kwargs: Any, env: Any, explicit_env: Any = None
    ) -> None:
        if not kwargs.get("account"):
            super().check_model_credentials(
                connection, kwargs=kwargs, env=env, explicit_env=explicit_env
            )

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        await self.ensure_system_dependencies(environment, ("curl", "bash"))
        target = None
        if self.options.wheel is not None:
            wheel = Path(self.options.wheel)
            target = PurePosixPath("/installed-agent") / wheel.name
            await environment.upload_file(wheel, str(target))
            await self.exec_as_root(
                environment, f"chmod a+r {shlex.quote(str(target))}"
            )
        await self.exec_as_agent(environment, install_script(self._version, target))

    @override
    def build_cli_flags(self) -> str:
        export_dir = EnvironmentPaths.agent_dir / EXPORT_DIRNAME
        return f"{super().build_cli_flags()} --output-dir {export_dir}".strip()

    @override
    def _build_config_toml(self) -> str:
        asked = ["thinking"]
        if self.options.max_price is not None:
            # Vibe's catalog has no prices, and the limit needs them.
            asked += ["input_price", "output_price"]
        config = without_harbor_choices(
            tomllib.loads(super()._build_config_toml()), asked
        )
        if self.options.settings:
            # Vibe then refuses a setting it does not use, instead of running the
            # series as if the setting were on.
            settings = {"strict_config": True, **self.options.settings}
            config = merge_settings(config, settings)
        return toml.dumps(config)

    @override
    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        try:
            if self.options.account:
                await self._run_with_account(instruction, environment)
            else:
                await super().run(instruction, environment, context)
        finally:
            await self._make_logs_copyable(environment)

    async def _make_logs_copyable(self, environment: BaseEnvironment) -> None:
        """Best effort: the trial's result does not depend on it."""
        script = copyable_script(EnvironmentPaths.agent_dir)
        try:
            done = await environment.exec(script, user="root", timeout_sec=60)
        except Exception as error:
            self.logger.warning("Some logs may be missing: %s", error)
            return
        if done.return_code != 0:
            self.logger.warning("Some logs may be missing: %s", done.stderr)

    async def _run_with_account(
        self, instruction: str, environment: BaseEnvironment
    ) -> None:
        await self._reset_account_home(environment)
        # No API key: Vibe prefers one to the sign-in.
        env = {"VIBE_HOME": str(ACCOUNT_HOME), "VIBE_TOKEN_STORE": "file"}
        config_path = f"{ACCOUNT_HOME}/config.toml"
        setup = (
            f"cat > {config_path} <<'VIBE_CONFIG_EOF'\n"
            f"{self._build_config_toml()}VIBE_CONFIG_EOF"
        )
        if register := self._build_register_mcp_servers_command(config_path):
            setup += f"\n{register}"
        await self.exec_as_agent(environment, setup, env=env)
        # The command Harbor runs with an API key.
        output = EnvironmentPaths.agent_dir / self._OUTPUT_FILENAME
        await self.exec_as_agent(
            environment,
            'export PATH="$HOME/.local/bin:$PATH"; '
            f"vibe --auto-approve --trust --output text {self.build_cli_flags()} "
            f"--prompt={shlex.quote(instruction)} 2>&1 </dev/null | tee {output}",
            env=env,
        )

    async def _reset_account_home(self, environment: BaseEnvironment) -> None:
        tokens = ACCOUNT_HOME / TOKENS_FILENAME
        found = await environment.exec(f"test -s {tokens}", user="root")
        if found.return_code != 0:
            raise AgentAuthenticationError(f"No Vibe sign-in at {tokens}")
        agent = await self.exec_as_agent(environment, "id -u")
        # Where Harbor looks for Vibe's sessions.
        logs = self._REMOTE_VIBE_HOME / "logs"
        await self.exec_as_root(
            environment, reset_script(ACCOUNT_HOME, logs, agent.stdout.strip())
        )
