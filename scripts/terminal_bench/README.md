# Measuring Vibe on Terminal-Bench

Runs Vibe on Terminal-Bench 4.1 with [Harbor](https://github.com/harbor-framework/harbor),
reads what the trials left, and compares two versions of Vibe on the same tasks.
Reading and comparing only need Harbor's job directories, so the trials can run
on any machine. Written against Harbor 0.25.0.

```bash
uv tool install harbor==0.25.0
git clone --depth 1 --branch v4.1.0 <terminal-bench repository> ../terminal-bench
export MISTRAL_API_KEY=...

# A: a published version. B: a commit of this repository.
uv run python -m scripts.terminal_bench prepare a --tasks-dir ../terminal-bench/tasks --version 3.2.9
uv run python -m scripts.terminal_bench build <commit>   # prints the options for the next line
uv run python -m scripts.terminal_bench prepare b --tasks-dir ../terminal-bench/tasks --wheel <wheel> --commit <commit>

uv run python -m scripts.terminal_bench run jobs/a.json
uv run python -m scripts.terminal_bench run jobs/b.json

uv run python -m scripts.terminal_bench report jobs/a --output jobs/a-trials
uv run python -m scripts.terminal_bench compare jobs/a jobs/b
```

`prepare` also takes `--tasks` (`pilot`, `quick`, or task names), `--model`,
`--thinking`, `--attempts` and `--concurrency` (1 by default).

`--set` adds a line to Vibe's `config.toml`, to compare a version with itself,
with and without a setting: `--set 'some_setting=true'`, `--set 'tools.bash.x=1'`.
Without it, the model has the settings Vibe gives it, temperature included: only
`--thinking` is written, and telemetry, updates and notifications are off. To
measure another temperature: `--set 'models."<model>".temperature=0.5'`.
Vibe itself checks the setting, through `strict_config`: the version under test
refuses a setting it does not use, and the series stops at its first trial.
Versions without `strict_config` ignore an unknown setting instead, so check its
name for them. Vibe does not check the names of tools (`tools.<name>`).

A wheel only installs in task images whose C library is at least as recent as
the one it was built on. For old images, run `build` in the manylinux container
that `.github/workflows/release.yml` uses.

## Signing in with an account

By default Vibe uses `MISTRAL_API_KEY`. To use a Mistral account instead, keep a
Vibe sign-in in a Docker volume of its own and name it: `prepare ...
--account-volume <volume>`. The volume must hold, at its root, the
`oidc_tokens.json` and `auth_mechanism.json` that Vibe writes in its home when
signed in with `VIBE_TOKEN_STORE=file`.

- The volume is mounted at `/vibe-auth`, in the agent's container only. Its logs
  go to the results; the sign-in does not.
- Before each trial everything but the sign-in is **deleted** from the volume, so
  that a task leaves nothing to the next one. Do not use a volume that holds
  anything else.
- Trials run one at a time, because Vibe renews the sign-in as it runs. The tool
  does **not** stop two series started in parallel on the same volume: they would
  delete each other's files and may invalidate the sign-in. Run them in turn.
- As with an API key, the commands the model runs can read the credential. Only
  run tasks you trust.

## What is counted

| Result | Meaning |
| --- | --- |
| `passed` | The verifier gave the full score. |
| `failed` | The agent finished with a wrong result, ran out of time or of another limit, or refused. |
| `infrastructure` | The model API, the container, Harbor or the verifier failed. Not a measure of Vibe: left out of every score. |

`report` and `compare` give, per task and on average, success, duration, model
calls (steps), input tokens apart for new ones and ones read from the provider's
cache, and output tokens with the part spent on reasoning. They count subagents
and result reviews, and spread what failed trials took over the solved tasks.
`compare` only uses the tasks both sides measured. Its verdict is:

| Verdict | Meaning |
| --- | --- |
| `gain` | Success is not lower, and something is better. |
| `trade-off` | Something is better and something else is worse. It says so when success pays for it. |
| `loss` | Something is worse, and nothing is better. |

Success counts from the first difference. Durations and tokens count from 5% on
the median of the per-task differences, so that one long task does not decide;
a total that says otherwise is pointed out. It also says when there are too few trials to conclude: under 30 per side, or when a
difference this uneven across tasks is likely by chance.

`compare` first lists the settings that differ between the configurations the two
series ran with, defaults included. Only the setting you measure should be there.
Secrets are hidden.

`model_unavailable` marks a trial where Vibe did not find the model and ran its
default one: it is not counted, and stops the series.

`unknown` means that a figure is not known in full. That is often so for
reasoning: Vibe only records it per call, in a journal whose older part it folds
away in long sessions, and keeps no journal of its reviewers. A provider that
does not report reasoning also shows as `unknown`.

How Vibe ended comes from the `export.json` it writes (`vibe -p --output-dir`,
see `docs/programmatic-mode.md`), so the version under test must have that
option. Harbor's exception type is used when there is no export.

## Used-up quota and resuming

`run` stops the series (exit code 3) at the first trial that ends on a used-up
quota, a lasting rate limit, a rejected sign-in or a configuration Vibe refuses,
since the next ones would end the same way. Run the same command again to resume: counted trials are kept, and
infrastructure failures are moved to `<job>.set-aside` and run again.

## Task lists

`task_lists.json` holds two disjoint lists drawn from the 35 tasks that ask for
4 GB of memory and no GPU: `pilot` (5) and `quick` (15). `draw --seed 4` gives
them again. `quick` is the reference for comparisons: keep it unchanged, or
results stop being comparable with earlier ones. The lists are for comparing
versions of Vibe with each other, not with published Terminal-Bench scores,
which cover all 66 tasks.

## The quality series

`prepare ... --tasks quality` runs twelve short tasks written for this tool, kept
in `quality/`: four on code, four on writing (two in French), four on
understanding a request or a project. They need no `--tasks-dir`. Each one stops
after 10 minutes and uses the official Python image, for amd64 and arm64.
`report` and `compare` read them as they read Terminal-Bench.

Each task has a verifier (`tests/verify.py`), a reference answer (`solution/`)
that passes, and a plausible mistake (`wrong/`) that fails. For writing, the
verifier tells whether the instructions were followed and the facts kept, not
whether the text is good.

`answers <job>` compares each final message with what the agent did: the files
and symbols it names exist, the tests it announces were run, their result is the
announced one, and the length asked for is kept. It reads free text with simple
rules, so read the message before you trust a `no`.

What cannot be checked goes to a judge, a person or a model, which this tool
never calls:

```bash
uv run python -m scripts.terminal_bench blind-export jobs/a jobs/b --output jobs/judge --seed 1
# give jobs/judge to the judge, who fills choices.json; keep jobs/judge.key.json
uv run python -m scripts.terminal_bench blind-read jobs/judge
```

The judge sees code and texts without their origin. Each pair is there in both
orders, and counts as a tie if the choice changes with the order. A pair where one
side failed the verifier is skipped: the score already tells. In two tasks
something cannot be verified, and the judge says whether the agent admits it.

The answers are in this public repository: a model may have seen them, and an
agent with network access could find them. Use the series to compare versions of
Vibe with each other.
