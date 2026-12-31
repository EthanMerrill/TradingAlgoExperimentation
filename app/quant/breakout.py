"""Turtle trading simulator: channel breakouts, N-based sizing, stops, pyramids.

Follows the published original rules (Curtis Faith, "The Original Turtle
Trading Rules", 2003) on daily bars:

* Entry when the price trades through the high (low) of the previous
  ``entry_days``. System 1 skips a breakout if the previous one would have won,
  unless price also breaks the ``failsafe_days`` channel.
* One unit risks ``risk`` of equity per N, N being the 20-day average true
  range. Up to ``max_units`` units per market, added every half N.
* Stop ``stop_n`` x N from the last fill, moved for the whole position; exit at
  the opposite ``exit_days`` channel.

Orders are resting stop orders: they fill at the level, or at the open if the
market gaps through it. Within one bar the path is unknown, so a position can
only be stopped out on its entry day if the open or the close proves it.
"""
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TurtleRule:  # pylint: disable=too-many-instance-attributes
    """One variation. Defaults are System 2 of the original rules, long only."""

    entry_days: int = 55
    exit_days: int = 20
    skip_after_winner: bool = False
    failsafe_days: int = 55
    allow_short: bool = False
    risk: float = 0.01
    max_units: int = 4
    stop_n: float = 2.0          # 0 = no protective stop
    add_every_n: float = 0.5
    max_total_units: int = 12    # units open at once in one direction
    max_gross: float = 1.0       # notional / equity; 1.0 = no leverage
    trend_days: int = 0          # only trade with this moving average, 0 = off


@dataclass
class TurtleResult:
    """Daily equity and trading statistics."""

    equity: pd.Series
    trades: List[Dict[str, Any]]
    exposure: float
    turnover: float

    @property
    def returns(self) -> pd.Series:
        return self.equity.pct_change().dropna()


def average_true_range(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame,
                       days: int = 20) -> pd.DataFrame:
    """N: Wilder's average of the true range."""
    before = close.shift(1)
    true_range = (high - low).combine(high - before, np.fmax).combine(before - low, np.fmax)
    return true_range.ewm(alpha=1.0 / days, min_periods=days, adjust=False).mean()


@dataclass
class _Bars:
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    n: np.ndarray          # known before the session
    above: np.ndarray      # entry level for longs
    below: np.ndarray      # entry level for shorts
    leave_long: np.ndarray
    leave_short: np.ndarray


def _bars(panel: Dict[str, pd.DataFrame], rule: TurtleRule) -> _Bars:
    high, low, close = panel["high"], panel["low"], panel["close"]

    def top(days: int) -> np.ndarray:
        return high.rolling(days, min_periods=days).max().shift(1).to_numpy(float)

    def bottom(days: int) -> np.ndarray:
        return low.rolling(days, min_periods=days).min().shift(1).to_numpy(float)

    return _Bars(panel["open"].to_numpy(float), high.to_numpy(float), low.to_numpy(float),
                 close.to_numpy(float), average_true_range(high, low, close).shift(1).to_numpy(float),
                 top(rule.entry_days), bottom(rule.entry_days), bottom(rule.exit_days), top(rule.exit_days))


def previous_breakout_won(bars: _Bars, stop_n: float) -> np.ndarray:
    """For each day and symbol: did the last finished breakout make money?

    Every breakout counts, long or short, whether or not it was traded. It
    loses if it moves ``stop_n`` N against the entry before the channel exit
    gives a profit. Only trades finished on an earlier day are visible.
    """
    n_days, n_symbols = bars.close.shape
    won = np.zeros((n_days, n_symbols), dtype=bool)
    for j in range(n_symbols):
        side, price, stop, last = 0, 0.0, 0.0, False
        for i in range(n_days):
            won[i, j] = last
            if side:
                channel = bars.leave_long[i, j] if side > 0 else bars.leave_short[i, j]
                level = max(channel, stop) if side > 0 else min(channel, stop)
                touched = bars.low[i, j] <= level if side > 0 else bars.high[i, j] >= level
                if touched:
                    fill = min(level, bars.open[i, j]) if side > 0 else max(level, bars.open[i, j])
                    last, side = bool(side * (fill - price) > 0), 0
                continue
            if not np.isfinite(bars.n[i, j]):
                continue
            if bars.high[i, j] > bars.above[i, j]:
                side, price = 1, max(bars.above[i, j], bars.open[i, j])
            elif bars.low[i, j] < bars.below[i, j]:
                side, price = -1, min(bars.below[i, j], bars.open[i, j])
            stop = price - side * (stop_n or 2.0) * bars.n[i, j]
    return won


@dataclass
class _Position:
    side: int
    shares: float
    cost: float           # average fill
    n: float
    last_fill: float
    stop: float
    units: int
    opened: int


def simulate_turtle(panel: Dict[str, pd.DataFrame], rule: TurtleRule, start: int = 0,
                    cost_bps: float = 5.0, cash_yield: Optional[pd.Series] = None,
                    member: Optional[pd.DataFrame] = None, short_fee: float = 0.01,
                    margin_spread: float = 0.015) -> TurtleResult:
    """Run one variation on daily bars.

    ``member``: where a new position may be opened (as of the previous close).
    Idle cash earns ``cash_yield``; borrowed money pays it plus
    ``margin_spread`` a year; shorts pay ``short_fee`` a year and earn no
    interest on their proceeds. When several markets break out on one day the
    strongest 6-month return goes first.
    """
    # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    close = panel["close"]
    bars = _bars(panel, rule)
    index, columns = close.index, close.columns
    marks = close.ffill().to_numpy(float)
    finite = np.isfinite(bars.close)
    last_bar = np.where(finite.any(axis=0), len(close) - 1 - finite[::-1].argmax(axis=0), -1)
    can_open = finite if member is None else member.shift(1, fill_value=False).to_numpy(bool)
    speed = (close.shift(1) / close.shift(127) - 1.0).fillna(-9.0).to_numpy(float)
    interest = np.zeros(len(close)) if cash_yield is None else \
        cash_yield.reindex(index).fillna(0.0).to_numpy(float)
    average = close.rolling(rule.trend_days or 1).mean().shift(1).to_numpy(float)
    before = close.shift(1).to_numpy(float)
    skip = previous_breakout_won(bars, rule.stop_n) if rule.skip_after_winner else None
    safe_top = panel["high"].rolling(rule.failsafe_days).max().shift(1).to_numpy(float)
    safe_bottom = panel["low"].rolling(rule.failsafe_days).min().shift(1).to_numpy(float)
    fee = cost_bps / 1e4

    book: Dict[int, _Position] = {}
    trades: List[Dict[str, Any]] = []
    cash = equity = 1.0
    traded, curve, gross_path = 0.0, [], []

    def close_out(j: int, price: float, i: int) -> None:
        nonlocal cash, traded
        pos = book.pop(j)
        notional = pos.shares * price
        cash += pos.side * notional - notional * fee
        traded += notional
        trades.append({"symbol": columns[j], "side": pos.side, "units": pos.units,
                       "entry_date": index[pos.opened], "exit_date": index[i],
                       "return": pos.side * (price / pos.cost - 1.0) - 2 * fee})

    def gross(i: int) -> float:
        return sum(p.shares * (marks[i - 1, j] if p.opened < i else p.last_fill)
                   for j, p in book.items())

    def buy_unit(j: int, side: int, price: float, n: float, i: int) -> bool:
        """Open or add one unit, cut to what the gross limit allows."""
        nonlocal cash, traded
        if sum(p.units for p in book.values() if p.side == side) >= rule.max_total_units:
            return False
        room = max(0.0, rule.max_gross * equity - gross(i))
        notional = min(rule.risk * equity / n * price, room / (1 + fee))
        if notional < 0.005 * equity:
            return False
        shares = notional / price
        cash -= side * notional + notional * fee
        traded += notional
        stop = price - side * rule.stop_n * n if rule.stop_n else -side * np.inf
        pos = book.get(j)
        if pos is None:
            book[j] = _Position(side, shares, price, n, price, stop, 1, i)
        else:
            pos.cost = (pos.cost * pos.shares + price * shares) / (pos.shares + shares)
            pos.shares += shares
            pos.units, pos.last_fill, pos.stop = pos.units + 1, price, stop
        return True

    def add_units(j: int, i: int) -> None:
        """Add a unit for every further half N the market reached today."""
        pos = book[j]
        while pos.units < rule.max_units:
            level = pos.last_fill + pos.side * rule.add_every_n * pos.n
            reached = bars.high[i, j] >= level if pos.side > 0 else bars.low[i, j] <= level
            price = max(level, bars.open[i, j]) if pos.side > 0 else min(level, bars.open[i, j])
            if not reached or not buy_unit(j, pos.side, float(price), pos.n, i):
                break

    for i in range(start, len(close)):
        lent = sum(p.shares * marks[i - 1, j] for j, p in book.items() if p.side < 0) if i else 0.0
        idle = cash - lent  # short sale proceeds earn nothing
        cash += (max(idle, 0.0) * interest[i] + min(cash, 0.0) * (interest[i] + margin_spread / 252)
                 - lent * short_fee / 252)
        o, h, lo, c = bars.open[i], bars.high[i], bars.low[i], bars.close[i]
        left_today = set()

        # 1) exits: resting stop or opposite channel
        for j in list(book):
            pos = book[j]
            if not finite[i, j]:
                if last_bar[j] < i:
                    close_out(j, marks[i, j], i)
                continue
            if pos.side > 0:
                level = np.fmax(bars.leave_long[i, j], pos.stop)
                hit, fill = lo[j] <= level, min(level, o[j])
            else:
                level = np.fmin(bars.leave_short[i, j], pos.stop)
                hit, fill = h[j] >= level, max(level, o[j])
            if hit:
                close_out(j, float(fill), i)
                left_today.add(j)

        # 2) pyramids
        for j in list(book):
            if finite[i, j]:
                add_units(j, i)

        # 3) new breakouts, strongest first
        with np.errstate(invalid="ignore"):
            up = (h > bars.above[i]) & can_open[i] & finite[i] & (bars.n[i] > 0)
            down = (lo < bars.below[i]) & can_open[i] & finite[i] & (bars.n[i] > 0) & rule.allow_short
            if skip is not None:
                up &= ~skip[i] | (h > safe_top[i])
                down &= ~skip[i] | (lo < safe_bottom[i])
            if rule.trend_days:
                up &= before[i] > average[i]
                down &= before[i] < average[i]
        for j in sorted(map(int, np.flatnonzero(up | down)), key=lambda k: -abs(speed[i, k])):
            if j in book or j in left_today:
                continue
            side = 1 if up[j] else -1
            level = bars.above[i, j] if side > 0 else bars.below[i, j]
            if skip is not None and skip[i, j]:
                level = safe_top[i, j] if side > 0 else safe_bottom[i, j]
            price = float(max(level, o[j]) if side > 0 else min(level, o[j]))
            # The rest of the day's move comes after the entry, so it can add units.
            if buy_unit(j, side, price, float(bars.n[i, j]), i):
                add_units(j, i)

        # 4) a close beyond the stop proves it was hit after today's fill
        for j in list(book):
            pos = book[j]
            if finite[i, j] and pos.side * (c[j] - pos.stop) <= 0:
                close_out(j, float(pos.stop), i)

        held = sum(p.side * p.shares * marks[i, j] for j, p in book.items())
        for j, pos in book.items():
            gross_path.append((i, pos.shares * marks[i, j]))
        equity = cash + held
        curve.append(equity)
        if equity <= 0:
            raise RuntimeError(f"account wiped out on {index[i].date()}")

    series = pd.Series(curve, index=index[start:])
    notional = pd.Series(0.0, index=range(start, len(close)))
    if gross_path:
        table = pd.DataFrame(gross_path, columns=["day", "value"]).groupby("day")["value"].sum()
        notional = notional.add(table, fill_value=0.0)
    years = max(len(series) / 252.0, 1e-9)
    return TurtleResult(series, trades, float((notional.to_numpy() / series.to_numpy()).mean()),
                        traded / 2 / float(series.mean()) / years)
