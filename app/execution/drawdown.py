"""Graduated, self-recovering drawdown control (pure functions).

The control has no state of its own. ``evaluate_drawdown`` replays the recorded
equity history, so a restart always reaches the same answer:

* Below the soft limit exposure is 1.0. Between the soft and hard limits it
  falls linearly to ``floor`` and stays there. The drawdown is measured from the
  highest equity in a rolling window of trading sessions.
* Beyond the hard limit new entries halt for ``cooloff_sessions`` full sessions.
  Entries then resume at the reduced exposure, and the halt re-arms from the
  equity at that point: a further fall of ``hard`` halts again. Without
  re-arming, an all-cash account could never trade its way out of the halt.

Only recorded sessions are visible, so a breach that appeared and healed
between two of them is not replayed. Deposits and withdrawals are not in the
history: a withdrawal looks like a loss and a deposit hides one.
"""
from bisect import bisect_right
from collections import deque
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Callable, Deque, List, Optional, Sequence, Tuple

Observation = Tuple[date, float]


@dataclass(frozen=True)
class DrawdownPolicy:
    """Limits for the graduated control (fractions, e.g. 0.15 = 15%)."""
    soft: float
    hard: float
    floor: float
    cooloff_sessions: int
    window_sessions: int

    def __post_init__(self) -> None:
        if not 0 <= self.soft < self.hard < 1:
            raise ValueError(
                f"drawdown limits must satisfy 0 <= soft < hard < 1 "
                f"(soft={self.soft}, hard={self.hard})")
        if not 0 < self.floor <= 1:
            raise ValueError(f"exposure floor {self.floor} must be in (0, 1]")
        if self.cooloff_sessions < 0 or self.window_sessions < 1:
            raise ValueError("cool-off must be >= 0 and window >= 1 sessions")


@dataclass(frozen=True)
class DrawdownStatus:
    """Outcome of the replay as of the last observation."""
    multiplier: float
    drawdown: float
    high_water_mark: float
    halted_since: Optional[date] = None
    sessions_remaining: int = 0

    @property
    def halted(self) -> bool:
        """True while new entries are in the cooling-off period."""
        return self.halted_since is not None


def exposure_for_drawdown(drawdown: float, policy: DrawdownPolicy) -> float:
    """1.0 up to the soft limit, linear to ``floor`` at the hard limit."""
    if drawdown <= policy.soft:
        return 1.0
    if drawdown >= policy.hard:
        return policy.floor
    progress = (drawdown - policy.soft) / (policy.hard - policy.soft)
    return 1.0 - progress * (1.0 - policy.floor)


class _RollingPeak:
    """Maximum of the values seen in the last ``window`` sessions."""

    def __init__(self, window: int):
        self._window = window
        self._items: Deque[Tuple[int, float]] = deque()

    def push(self, session: int, value: float) -> float:
        """Add a value and return the current peak."""
        while self._items and self._items[-1][1] <= value:
            self._items.pop()
        self._items.append((session, value))
        while session - self._items[0][0] >= self._window:
            self._items.popleft()
        return self._items[0][1]


def evaluate_drawdown(history: Sequence[Observation], policy: DrawdownPolicy,
                      is_session: Callable[[date], bool]) -> DrawdownStatus:
    """Replay ``history`` (oldest first; the last item is the live equity)."""
    if not history:
        raise ValueError("no equity observations")
    ordered = sorted(history, key=lambda obs: obs[0])   # stable within a day
    sessions = _session_days(ordered[0][0], ordered[-1][0], is_session)

    peak = _RollingPeak(policy.window_sessions)
    halt_peak = _RollingPeak(policy.window_sessions)
    halted_since: Optional[date] = None
    halted_at = 0
    high = equity = ordered[0][1]
    number = 0
    for day, equity in ordered:
        number = bisect_right(sessions, day)
        high = peak.push(number, equity)
        if halted_since is not None:
            if number - halted_at <= policy.cooloff_sessions:
                continue
            halted_since = None
            halt_peak = _RollingPeak(policy.window_sessions)
        reference = halt_peak.push(number, equity)
        if (reference - equity) / reference > policy.hard:
            halted_since, halted_at = day, number

    drawdown = (high - equity) / high
    remaining = 0
    if halted_since is not None:
        remaining = policy.cooloff_sessions - (number - halted_at) + 1
    return DrawdownStatus(
        multiplier=exposure_for_drawdown(drawdown, policy), drawdown=drawdown,
        high_water_mark=high, halted_since=halted_since,
        sessions_remaining=remaining)


def _session_days(first: date, last: date,
                  is_session: Callable[[date], bool]) -> List[date]:
    span = (last - first).days
    days = (first + timedelta(days=i) for i in range(span + 1))
    return [d for d in days if is_session(d)]
