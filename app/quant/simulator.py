"""Daily portfolio simulator: decide at the close, trade at the next open.

Deliberately simple so it can be checked by hand: long only, no leverage, one
cost figure per side, holdings marked at the last close. A name whose prices
stop for good is sold at its last close.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass
class SimResult:
    """Equity curve and trading statistics of one simulation."""

    equity: pd.Series
    turnover: float               # traded notional / 2 / average equity, per year
    exposure: float               # average invested share of equity
    trades: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def returns(self) -> pd.Series:
        return self.equity.pct_change().dropna()


def simulate(targets: pd.DataFrame, open_: pd.DataFrame, close: pd.DataFrame,
             cost_bps: float = 5.0, band: float = 0.0, start: int = 0,
             cash0: float = 1_000_000.0, whole_shares: bool = False,
             cash_yield: Optional[pd.Series] = None) -> SimResult:
    """Simulate a target table (semantics in :mod:`quant.policies`).

    ``band``: a resize smaller than ``band`` x target is skipped. Sells run
    before buys; if cash is short, buys are scaled down together.
    ``cash_yield``: optional daily return earned on idle cash.
    """
    want = targets.to_numpy(dtype=float)
    opens, closes = open_.to_numpy(dtype=float), close.to_numpy(dtype=float)
    marks = close.ffill().to_numpy(dtype=float)
    finite = np.isfinite(closes)
    n, m = closes.shape
    last_bar = np.where(finite.any(axis=0), n - 1 - finite[::-1].argmax(axis=0), -1)
    interest = np.zeros(n) if cash_yield is None else cash_yield.reindex(close.index).fillna(0.0).to_numpy()
    cost = cost_bps / 1e4

    shares, basis = np.zeros(m), np.zeros(m)
    entry_row = np.zeros(m, dtype=int)
    pending = np.full(m, np.nan)
    cash, traded = cash0, 0.0
    equity, invested = np.empty(n - start), np.empty(n - start)
    trades: List[Dict[str, Any]] = []

    def sell(j: int, quantity: float, price: float, row: int) -> None:
        nonlocal cash, traded
        cash += quantity * price * (1 - cost)
        traded += quantity * price
        shares[j] -= quantity
        if shares[j] <= 1e-9:
            shares[j] = 0.0
            trades.append({"symbol": close.columns[j], "entry_date": close.index[entry_row[j]],
                           "exit_date": close.index[row],
                           "return": price * (1 - cost) / basis[j] - 1.0})

    value = cash0
    for i in range(start, n):
        cash *= 1.0 + interest[i]
        # 1) yesterday's decisions at today's open
        active = np.flatnonzero(np.isfinite(pending))
        buys = []
        for j in active:
            price = opens[i, j]
            if not np.isfinite(price) or price <= 0:
                if last_bar[j] < i:
                    pending[j] = np.nan
                continue  # no trade today: the order waits for the next open
            goal = pending[j] * value / price
            if whole_shares:
                goal = np.floor(goal)
            pending[j] = np.nan
            gap = goal - shares[j]
            if goal > 0 and shares[j] > 0 and abs(gap) < band * goal:
                continue
            if gap < 0:
                sell(int(j), -gap, price, i)
            elif gap > 0:
                buys.append((j, gap, price))
        need = sum(q * p for _, q, p in buys) * (1 + cost)
        scale = min(1.0, max(cash, 0.0) / need) if need > 0 else 1.0
        for j, quantity, price in buys:
            quantity = np.floor(quantity * scale) if whole_shares else quantity * scale
            if quantity <= 0:
                continue
            paid = price * (1 + cost)
            if shares[j] == 0:
                entry_row[j], basis[j] = i, paid
            else:
                basis[j] = (basis[j] * shares[j] + paid * quantity) / (shares[j] + quantity)
            shares[j] += quantity
            cash -= quantity * paid
            traded += quantity * price
        # 2) names that stop trading: out at the last close
        for j in np.flatnonzero((shares > 0) & (last_bar <= i)):
            if i < n - 1:
                sell(int(j), shares[j], marks[i, j], i)
        # 3) mark, then take today's decisions
        held = np.flatnonzero(shares)
        stock = float(shares[held] @ marks[i, held])
        value = cash + stock
        equity[i - start], invested[i - start] = value, stock / value
        fresh = np.isfinite(want[i])
        pending[fresh] = want[i, fresh]

    curve = pd.Series(equity, index=close.index[start:])
    years = max(len(curve) / 252.0, 1e-9)
    return SimResult(curve, traded / 2 / curve.mean() / years, float(invested.mean()), trades)
