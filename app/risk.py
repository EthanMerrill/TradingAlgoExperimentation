"""Portfolio-level risk guard: daily loss limit, drawdown halt, manual halt.

Only gates NEW entries. Exits and protective orders must never consult this.
Fails CLOSED: if account data cannot be fetched or evaluated, new entries
are blocked (a blind bot must not open risk). An account with no session
history yet is not a failure — the drawdown check is simply skipped.

Drawdown has two modes. By default a breach of MAX_DRAWDOWN_HALT_PCT blocks
entries until a human steps in: once the account is all cash its equity cannot
recover by itself. With DRAWDOWN_SELF_RECOVERY on, exposure shrinks as the
drawdown grows and a breach halts entries for a cooling-off period only (see
``execution.drawdown``). ``exposure_multiplier`` is 1.0 in the default mode.

After reviewing a halt, set DRAWDOWN_BASELINE_DATE to measure the drawdown from
that day on. The limit itself stays in force.
"""
import logging
import os
import time
from datetime import date, datetime
from typing import Any, Callable, Dict, List, Optional

from execution.drawdown import (DrawdownPolicy, DrawdownStatus, Observation,
                                evaluate_drawdown)
from utils.calendar import to_eastern
from utils.datetime_ import get_session

logger = logging.getLogger(__name__)

_CACHE_TTL_S = 60.0
_HISTORY_LIMIT = 500
# History rows loaded per session of the rolling window (several cycles a day).
_ROWS_PER_SESSION = 10
_TRUTHY = {'1', 'true', 'yes', 'on'}


def _num(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _row_date(row: Dict[str, Any]) -> Optional[date]:
    """US/Eastern date of a session-metadata row, or None if unreadable."""
    created, stamp = row.get('created_at'), row.get('timestamp')
    try:
        if isinstance(created, datetime):
            return to_eastern(created).date()
        if created:
            return to_eastern(datetime.fromisoformat(
                str(created).replace('Z', '+00:00'))).date()
        return to_eastern(
            datetime.strptime(str(stamp), '%Y%m%d_%H%M%S')).date()
    except ValueError:
        return None


class RiskGuard:
    """Evaluates whether new entries are currently allowed."""

    def __init__(self, config: Any, get_account_info: Callable[[], Dict[str, Any]],
                 load_session_metadata: Optional[Callable[..., Any]] = None,
                 ttl: float = _CACHE_TTL_S):
        self._config = config
        self._get_account_info = get_account_info
        self._load_meta = load_session_metadata
        self._ttl = ttl
        self._cached_at: Optional[float] = None
        self._cached_reason: Optional[str] = None
        self._last_logged: Optional[str] = None
        self._multiplier: Optional[float] = None
        self._multiplier_fresh = False
        self._history_seen = False
        self.state: Dict[str, Any] = {}

    def _cfg(self, name: str, default: Any) -> Any:
        return getattr(self._config, name, default)

    @property
    def self_recovery(self) -> bool:
        """True when the graduated, self-recovering control is switched on."""
        return self._cfg('DRAWDOWN_SELF_RECOVERY', False) is True

    @property
    def exposure_known(self) -> bool:
        """False when ``exposure_multiplier`` is a fallback, not a measurement."""
        return not self.self_recovery or self._multiplier_fresh

    def exposure_multiplier(self) -> float:
        """Fraction of normal size to use for positions (floor..1.0).

        Always 1.0 unless self-recovery is on. It never returns 0: whether
        entries are allowed at all is ``entry_block_reason``'s answer. When the
        drawdown cannot be measured the last known value is used, or the floor.
        """
        if not self.self_recovery:
            return 1.0
        self._current_reason()
        if self._multiplier is not None:
            return self._multiplier
        try:
            floor = float(self._cfg('DRAWDOWN_EXPOSURE_FLOOR', 0.25))
        except (TypeError, ValueError):
            return 0.0
        return min(max(floor, 0.0), 1.0)

    def manual_halt_reason(self) -> Optional[str]:
        if os.environ.get('TRADING_HALTED', '').strip().lower() in _TRUTHY:
            return "manual halt: TRADING_HALTED env var is set"
        if self._cfg('TRADING_HALTED', False) is True:
            return "manual halt: trading.halted is true in config"
        return None

    def entry_block_reason(self) -> Optional[str]:
        """Return a reason string if new entries are blocked, else None."""
        return self.manual_halt_reason() or self._current_reason()

    def _current_reason(self) -> Optional[str]:
        """Account/loss/drawdown verdict, cached for the TTL."""
        now = time.monotonic()
        if self._cached_at is not None and now - self._cached_at < self._ttl:
            return self._cached_reason
        try:
            reason = self._evaluate()
            cache = True
        except Exception as e:  # pylint: disable=broad-exception-caught
            reason = f"risk check unavailable ({e}) — failing closed"
            self._multiplier_fresh = False
            cache = False  # retry on the next call rather than for a full TTL
        if cache:
            self._cached_at = now
            self._cached_reason = reason
        else:
            self._cached_at = None
        if reason and reason != self._last_logged:
            logger.warning("RISK HALT — new entries blocked: %s", reason)
        self._last_logged = reason
        return reason

    def _evaluate(self) -> Optional[str]:
        info = self._get_account_info()
        if not isinstance(info, dict) or not info:
            raise RuntimeError("account info unavailable")
        for flag in ('trading_blocked', 'account_blocked',
                     'trade_suspended_by_user'):
            if info.get(flag) is True:
                self._multiplier_fresh = False
                return f"account status: {flag} is true"

        equity = _num(info.get('equity'))
        if equity is None or equity <= 0:
            raise RuntimeError(f"invalid account equity {info.get('equity')!r}")
        self.state = {'equity': equity}

        daily_reason = self._daily_loss_reason(equity, info)
        if self.self_recovery:
            # Evaluated even on a daily-loss day so the multiplier stays known.
            return self._graduated_reason(equity) or daily_reason
        return daily_reason or self._permanent_reason(equity)

    def _daily_loss_reason(self, equity: float,
                           info: Dict[str, Any]) -> Optional[str]:
        last_equity = _num(info.get('last_equity'))
        max_loss = float(self._cfg('MAX_DAILY_LOSS_PCT', 0.03))
        if last_equity is None or last_equity <= 0:
            raise RuntimeError("last_equity unavailable — cannot check daily loss")
        change = (equity - last_equity) / last_equity
        self.state['daily_change_pct'] = change
        if max_loss > 0 and change < -max_loss:
            return (f"daily loss limit: equity ${equity:,.2f} is "
                    f"{-change:.2%} below prior close ${last_equity:,.2f} "
                    f"(limit {max_loss:.2%})")
        return None

    def _permanent_reason(self, equity: float) -> Optional[str]:
        """Default mode: halt while equity is too far below its high."""
        max_dd = float(self._cfg('MAX_DRAWDOWN_HALT_PCT', 0.15))
        values = [v for row in self._history_rows(_HISTORY_LIMIT)
                  if (v := self._row_equity(row)) and self._counts(_row_date(row))]
        if not values:
            return None
        hwm = max(max(values), equity)
        dd = (hwm - equity) / hwm
        self.state['high_water_mark'] = hwm
        self.state['drawdown_pct'] = dd
        if max_dd > 0 and dd > max_dd:
            return (f"max drawdown halt: equity ${equity:,.2f} is "
                    f"{dd:.2%} below high-water mark ${hwm:,.2f} "
                    f"(limit {max_dd:.2%})")
        return None

    def _graduated_reason(self, equity: float) -> Optional[str]:
        """Self-recovering mode: scale exposure, halt only for a cool-off."""
        hard = float(self._cfg('MAX_DRAWDOWN_HALT_PCT', 0.15))
        if hard <= 0:
            self._multiplier, self._multiplier_fresh = 1.0, True
            return None
        policy = DrawdownPolicy(
            soft=float(self._cfg('DRAWDOWN_SOFT_LIMIT_PCT', 0.08)),
            hard=hard,
            floor=float(self._cfg('DRAWDOWN_EXPOSURE_FLOOR', 0.25)),
            cooloff_sessions=int(self._cfg('DRAWDOWN_COOLOFF_SESSIONS', 10)),
            window_sessions=int(self._cfg('DRAWDOWN_WINDOW_SESSIONS', 252)))
        history = self._equity_history(policy.window_sessions)
        history.append((to_eastern().date(), equity))
        status: DrawdownStatus = evaluate_drawdown(
            history, policy, lambda d: get_session(d) is not None)
        if status.multiplier != self._multiplier:
            logger.info("Drawdown %.2f%% from $%.2f: exposure multiplier %.2f",
                        status.drawdown * 100, status.high_water_mark,
                        status.multiplier)
        self._multiplier, self._multiplier_fresh = status.multiplier, True
        self.state.update({
            'high_water_mark': status.high_water_mark,
            'drawdown_pct': status.drawdown,
            'exposure_multiplier': status.multiplier,
            'halted_since': (status.halted_since.isoformat()
                             if status.halted_since else None),
            'halt_sessions_remaining': status.sessions_remaining,
        })
        if status.halted:
            return (f"max drawdown halt: limit {hard:.2%} breached on "
                    f"{status.halted_since}; entries resume at reduced size in "
                    f"{status.sessions_remaining} session(s)")
        return None

    def _equity_history(self, window_sessions: int) -> List[Observation]:
        """Recorded (ET date, equity), oldest first."""
        limit = max(_HISTORY_LIMIT, window_sessions * _ROWS_PER_SESSION)
        history: List[Observation] = []
        for row in reversed(self._history_rows(limit)):   # rows: newest first
            value = self._row_equity(row)
            if not value:
                continue
            day = _row_date(row)
            if day is None:
                raise RuntimeError("session history has an undated equity row")
            if self._counts(day):
                history.append((day, value))
        return history

    def _counts(self, day: Optional[date]) -> bool:
        """False for equity recorded before DRAWDOWN_BASELINE_DATE.

        An undated row counts: the drawdown may be overstated, never hidden.
        """
        baseline = self._cfg('DRAWDOWN_BASELINE_DATE', None)
        if not isinstance(baseline, str) or day is None:
            return True
        return day >= date.fromisoformat(baseline)

    @staticmethod
    def _row_equity(row: Any) -> Optional[float]:
        meta = row.get('metadata') if isinstance(row, dict) else None
        value = _num((meta or {}).get('portfolio_value'))
        return value if value and value > 0 else None

    def _history_rows(self, limit: int) -> List[Dict[str, Any]]:
        if self._load_meta is None:
            return []
        try:
            rows = self._load_meta(limit=limit) or []
        except Exception as e:  # pylint: disable=broad-exception-caught
            raise RuntimeError(f"session history unavailable: {e}") from e
        if rows:
            self._history_seen = True
        elif self._history_seen:
            # The store answers a failed query with an empty list. History that
            # existed a moment ago has not vanished: don't skip the check.
            raise RuntimeError("session history unavailable: store returned "
                               "no rows although it had some before")
        return rows
