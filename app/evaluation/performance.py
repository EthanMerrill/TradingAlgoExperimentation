"""Turn stored trades and daily snapshots into data that can be evaluated."""
import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, Iterable, List, Mapping, Optional

import numpy as np
import pandas as pd

from storage.backend import is_trim_row

UNATTRIBUTED = "unattributed"
# Stored and recomputed trade returns must agree to within this.
_RETURN_TOLERANCE = 0.005


@dataclass(frozen=True)
class Trade:
    """One completed round trip with trustworthy prices."""

    strategy: str
    exit_date: date
    ret: float  # fraction of entry notional, positive = profit (both sides)


@dataclass
class TradeSet:
    """Usable trades plus an account of everything left out, per strategy."""

    trades: Dict[str, List[Trade]] = field(default_factory=dict)
    excluded: Dict[str, Counter] = field(default_factory=dict)
    # Exit dates of trades with no recorded P&L: the daily snapshot loses
    # their unrealized P&L on that day without any realized P&L replacing it.
    unpriced_exits: Dict[str, List[date]] = field(default_factory=dict)


def as_number(value: Any) -> Optional[float]:
    """Finite float, or None."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _utc_date(value: Any) -> Optional[date]:
    try:
        ts = pd.Timestamp(value)
    except (TypeError, ValueError):
        return None
    if ts is pd.NaT:
        return None
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC")
    return ts.date()


def _trade_return(row: Mapping[str, Any]) -> Optional[float]:
    """Return recomputed from prices, or None if a price is missing."""
    entry, exit_price = as_number(row.get("entry_price")), as_number(
        row.get("exit_price"))
    if entry is None or exit_price is None or entry <= 0 or exit_price <= 0:
        return None
    sign = -1.0 if row.get("side") == "short" else 1.0
    return sign * (exit_price - entry) / entry


def collect_trades(rows: Iterable[Mapping[str, Any]], before: date) -> TradeSet:
    """Clean ``closed_trades`` rows that exited strictly before ``before``.

    Trades broken by bookkeeping are counted under a reason, never scored: no
    exit date or price, an ESTIMATED exit price, or a stored return that
    contradicts the prices. Partial sales are skipped: a rebalance trims
    winners, so counting them as round trips would inflate the win rate.
    """
    out = TradeSet()
    for row in rows:
        if is_trim_row(row):
            continue
        name = str(row.get("strategy_name") or UNATTRIBUTED)
        exit_date = _utc_date(row.get("exit_date"))
        if exit_date is not None and exit_date >= before:
            continue
        ret, stored = _trade_return(row), as_number(row.get("realized_return"))
        reason = None
        if exit_date is None:
            reason = "no_exit_date"
        elif ret is None:
            reason = "no_price"
        elif row.get("exit_price_estimated"):
            reason = "estimated_exit"
        elif stored is not None and abs(stored - ret) > _RETURN_TOLERANCE:
            reason = "return_mismatch"

        if stored is None and exit_date is not None:
            out.unpriced_exits.setdefault(name, []).append(exit_date)
        if reason or exit_date is None or ret is None:
            out.excluded.setdefault(name, Counter())[reason or "unknown"] += 1
        else:
            out.trades.setdefault(name, []).append(Trade(name, exit_date, ret))
    for trades in out.trades.values():
        trades.sort(key=lambda t: (t.exit_date, t.ret))
    return out


def daily_returns(rows: Iterable[Mapping[str, Any]], strategy: str,
                  before: date, since: date = date.min,
                  unpriced_exits: Iterable[date] = ()) -> pd.DataFrame:
    """Daily return on allocated capital from ``strategy_daily_performance``.

    ``realized_pnl`` is the running total of the position book and
    ``unrealized_pnl`` is a level, so a day's P&L is the CHANGE in their sum.
    It is divided by the PREVIOUS row's budget, so a changed allocation does
    not look like a gain or loss.

    Returns a frame indexed by date with ``ret`` and ``single_session`` (False
    when snapshots are missing in between: usable for drawdown, not for daily
    volatility).  Weekend rows are ignored, and days on which a trade closed
    without a recorded P&L are dropped because their change is an artefact.
    """
    levels = {}
    for row in rows:
        day = _utc_date(row.get("snapshot_date"))
        realized = as_number(row.get("realized_pnl"))
        unrealized = as_number(row.get("unrealized_pnl"))
        if (row.get("strategy_name") != strategy or day is None
                or not since <= day < before or day.weekday() >= 5
                or realized is None or unrealized is None):
            continue
        levels[day] = (realized + unrealized, as_number(row.get("budget_notional")))

    days = sorted(levels)
    broken = set(unpriced_exits)
    out = []
    for prev, day in zip(days, days[1:]):
        budget = levels[prev][1]
        if not budget or budget <= 0:
            continue
        # A trade closed after the previous day's snapshot shows up today.
        if any(prev <= exit_day <= day for exit_day in broken):
            continue
        out.append((day, (levels[day][0] - levels[prev][0]) / budget,
                    int(np.busday_count(prev, day)) == 1))
    frame = pd.DataFrame(out, columns=["date", "ret", "single_session"])
    return frame.astype({"ret": float, "single_session": bool}).set_index("date")
