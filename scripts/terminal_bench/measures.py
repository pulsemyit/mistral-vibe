"""What is compared between two series, and what the differences amount to."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import comb, inf, isfinite
from statistics import fmean, median

from scripts.terminal_bench.trials import Status, Trial

# Relative difference below which a duration or a token count is the same.
SAME_COST = 0.05
# With fewer trials per side, one trial moves success by more than 3 points.
ENOUGH_TRIALS = 30
CHANCE = 0.05


@dataclass(frozen=True)
class Measure:
    label: str
    read: Callable[[Trial], float | None]
    is_success: bool = False
    # Weighs in the verdict. Steps and reasoning only explain the others.
    decides: bool = True
    # Also given per solved task.
    per_solved: bool = False


PASSED = Measure("Passed", lambda t: float(t.status is Status.PASSED), is_success=True)
SCORE = Measure("Score", lambda t: t.score, is_success=True)
DURATION = Measure("Duration (s)", lambda t: t.duration_s, per_solved=True)
COSTS = (
    DURATION,
    Measure("Steps", lambda t: t.steps, decides=False),
    Measure("New input tokens", lambda t: t.new_input_tokens, per_solved=True),
    Measure("Cached input tokens", lambda t: t.cached_input_tokens, per_solved=True),
    Measure("Output tokens", lambda t: t.output_tokens, per_solved=True),
    Measure("of which reasoning", lambda t: t.reasoning_tokens, decides=False),
)

# The counted trials of each task, on one side.
type Side = Mapping[str, Sequence[Trial]]


def mean(trials: Sequence[Trial], measure: Measure) -> float | None:
    """The measure's mean, unknown as soon as it is for one of the trials."""
    values = [v for t in trials if (v := measure.read(t)) is not None]
    return fmean(values) if values and len(values) == len(trials) else None


def relative(a: float | None, b: float | None) -> float | None:
    """B against A, as a fraction of A; None when there is no such figure."""
    if a is None or b is None or not isfinite(a) or not isfinite(b):
        return None
    if a == b:
        return 0.0
    return (b - a) / a if a else None


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact probability of a split at least this uneven by chance."""
    n = wins + losses
    tail = sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n
    return min(1.0, 2 * tail)


@dataclass(frozen=True)
class Change:
    """A measure on the tasks where both sides know it: (A, B) per task."""

    measure: Measure
    tasks: dict[str, tuple[float, float]]

    @property
    def a(self) -> float:
        return fmean(a for a, _ in self.tasks.values())

    @property
    def b(self) -> float:
        return fmean(b for _, b in self.tasks.values())

    @property
    def better(self) -> int:
        """Tasks on which B does better than A."""
        return sum(self._gain(a, b) > 0 for a, b in self.tasks.values())

    @property
    def worse(self) -> int:
        return sum(self._gain(a, b) < 0 for a, b in self.tasks.values())

    @property
    def chance(self) -> float:
        return sign_test(self.better, self.worse)

    @property
    def typical(self) -> float:
        """B against A on the median task, which one long task does not move."""
        ratios = [relative(a, b) for a, b in self.tasks.values()]
        # Without a figure, A took nothing and B something.
        return median(inf if ratio is None else ratio for ratio in ratios)

    @property
    def direction(self) -> int:
        """1 when B is better, -1 when it is worse, 0 when the same.

        Success is judged on its mean, a cost on the median task.
        """
        if not self.tasks:
            return 0
        if self.measure.is_success:
            return _sign(self.b - self.a, 1e-9)
        return _sign(-self.typical, SAME_COST)

    @property
    def total_disagrees(self) -> bool:
        """Whether a cost moves otherwise in total than on the median task."""
        if not self.tasks or self.measure.is_success:
            return False
        total = _sign(self.a - self.b, SAME_COST * self.a)
        return total not in {0, self.direction}

    def _gain(self, a: float, b: float) -> float:
        return b - a if self.measure.is_success else a - b


def _sign(gain: float, margin: float) -> int:
    return 0 if abs(gain) <= margin else 1 if gain > 0 else -1


def change(a: Side, b: Side, measure: Measure) -> Change:
    tasks = {}
    for task in a:
        value_a, value_b = mean(a[task], measure), mean(b[task], measure)
        if value_a is not None and value_b is not None:
            tasks[task] = (value_a, value_b)
    return Change(measure, tasks)


def per_solved(cost: Change, passed: Change) -> tuple[float | None, float | None]:
    """What each side spends, failures included, for each task it solves.

    Each task weighs the same, however many trials it got on either side.
    Infinite for a side that solved none, None without a known cost.
    """
    if not cost.tasks:
        return None, None
    solved = [passed.tasks[task] for task in cost.tasks]
    solved_a, solved_b = sum(a for a, _ in solved), sum(b for _, b in solved)
    return (
        sum(a for a, _ in cost.tasks.values()) / solved_a if solved_a else inf,
        sum(b for _, b in cost.tasks.values()) / solved_b if solved_b else inf,
    )


def verdict(changes: Sequence[Change], trials: int) -> str:
    """One line on what B brings, and one on what keeps it from being sure.

    ``trials`` is the number of trials of the side that has the fewest.
    """
    deciding = [c for c in changes if c.measure.decides]
    better = [c for c in deciding if c.direction > 0]
    worse = [c for c in deciding if c.direction < 0]
    if better and any(c.measure.is_success for c in worse):
        text = f"trade-off, B SUCCEEDS LESS: better {_names(better)}; worse {_names(worse)}"
    elif better and worse:
        text = f"trade-off: better {_names(better)}; worse {_names(worse)}"
    elif better:
        text = f"gain: better {_names(better)}, nothing worse"
    elif worse:
        text = f"loss: worse {_names(worse)}, nothing better"
    else:
        text = "no difference"
    lines = [f"Verdict: {text}."]
    if missing := [c for c in deciding if not c.tasks]:
        lines.append(f"Unknown, left out of the verdict: {_names(missing)}.")
    if uneven := [c for c in deciding if c.total_disagrees]:
        lines.append(
            f"The total says otherwise, because of a few tasks: {_names(uneven)}."
        )
    doubts = []
    if trials < ENOUGH_TRIALS:
        doubts.append(f"{trials} trials per side, {ENOUGH_TRIALS} wanted")
    if unsure := [c for c in (*better, *worse) if c.chance >= CHANCE]:
        doubts.append(f"could be chance: {_names(unsure)}")
    if doubts:
        lines.append(f"Too few trials to conclude ({'; '.join(doubts)}).")
    return "\n".join(lines)


def _names(changes: Sequence[Change]) -> str:
    return ", ".join(c.measure.label.removesuffix(" (s)").lower() for c in changes)
