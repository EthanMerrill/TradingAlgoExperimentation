#!/usr/bin/env python3
"""Allocation lab: does moving capital between strategies every week pay?

Walk-forward by construction: on the last session of each week a rule sees
only returns up to that close, and its weights earn from the next session on.

* Baseline: the same strategies at fixed base weights, reset weekly.
* Costs: every dollar moved between strategies pays ``--cost-bps`` twice (sold
  in one, bought in the other). Costs inside a strategy are in its returns.
* Idle capital earns the T-bill return.
* DESIGN ends 2021-12-31, HOLDOUT starts 2022-01-01 (same split as the strategy
  lab). The best rule on DESIGN is the one judged on HOLDOUT.
* Timing test: the rule's own weight path, shifted in time by a random number
  of weeks. That keeps its average weights and turnover and removes only the
  timing. A rule that beats fixed weights but not its shifted self has found a
  better average mix, not a way to time it.

    python app/research/allocation_lab.py --lab out/lab3 --out out/alloc3
"""
import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # noqa: E402

from evaluation.metrics import (  # noqa: E402
    annualised_return, equity_curve, max_drawdown, pbo_cscv, sharpe, stationary_bootstrap_indices)
from quant import allocation  # noqa: E402

SPLIT = pd.Timestamp("2022-01-01")
MIN_HISTORY = 252
# One plain representative per family, picked by family and not by result.
FAMILIES = [
    "etf_rotation", "risk_parity", "vigilant_g4", "qqq_200dma", "low_vol_sectors",
    "live_sharpe_top20_W", "lowvol_top20_M", "reversal_1m_top20_M", "breakout_55_20", "bollinger_dip_20",
]
PERIODS = {"full": slice(None), "design": slice(None, SPLIT - pd.Timedelta(days=1)),
           "holdout": slice(SPLIT, None)}


def sleeve_sets(columns: List[str]) -> Dict[str, pd.Series]:
    """Named groups of strategies with their base weights."""
    single = [c for c in columns if c != "SPY" and not c.startswith("mix_")]
    out = {"everything": pd.Series(1.0 / len(single), index=single)}
    family = [c for c in FAMILIES if c in single]
    if len(family) > 1:
        out["families"] = pd.Series(1.0 / len(family), index=family)
    live = {"etf_rotation": 0.75, "live_sharpe_top5_W": 0.25}
    if set(live) <= set(single):
        out["live"] = pd.Series(live)
    return out


def week_ends(index: pd.DatetimeIndex, first: int) -> np.ndarray:
    """Rows of the last session of each complete week, from row ``first`` on."""
    week = index.to_period("W-SUN")
    last = np.flatnonzero(np.append(week[1:] != week[:-1], False))
    return last[last >= first]


def weight_path(over_cash: pd.DataFrame, base: pd.Series, rule: allocation.AllocationRule,
                days: np.ndarray, turnover_limit: float) -> np.ndarray:
    """Weights decided on each of ``days`` (rows) from returns up to that row."""
    previous, out = base.copy(), []
    for i in days:
        previous = allocation.limit_turnover(
            rule(base, over_cash.iloc[:i + 1]), previous, turnover_limit)
        out.append(previous.to_numpy())
    return np.array(out)


def book_returns(returns: np.ndarray, cash: np.ndarray, days: np.ndarray, weights: np.ndarray,
                 cost_bps: float) -> Tuple[np.ndarray, float]:
    """Daily returns from the first decision on, and yearly turnover.

    Weights drift with the market inside a week and are reset at its end.
    """
    first = days[0] + 1
    out = np.empty(len(returns) - first)
    held = weights[0].copy()  # the starting position is not charged to the rule
    turn, moved_total = 0, 0.0
    for i in range(first, len(returns)):
        fee = 0.0
        if turn < len(days) and i == days[turn] + 1:
            moved = float(np.abs(weights[turn] - held).sum())
            moved_total += moved / 2
            fee = moved * cost_bps / 1e4
            held = weights[turn].copy()
            turn += 1
        gain = float(held @ returns[i] + (1.0 - held.sum()) * cash[i]) - fee
        out[i - first] = gain
        held = held * (1.0 + returns[i]) / (1.0 + gain)
    return out, moved_total / (len(out) / 252.0)


def stats(r: pd.Series, cash: pd.Series) -> Dict[str, float]:
    """CAGR, Sharpe above cash and worst drawdown."""
    return {"cagr": round(annualised_return(r), 4), "sharpe": round(sharpe(r - cash.reindex(r.index)), 3),
            "max_dd": round(float(max_drawdown(equity_curve(r))), 4)}


def sharpe_gap(a: pd.Series, b: pd.Series, draws: int = 2000, seed: int = 0) -> Dict[str, float]:
    """Paired bootstrap of Sharpe(a) - Sharpe(b); inputs are above cash."""
    pair = np.column_stack([a.to_numpy(), b.to_numpy()])
    rng = np.random.default_rng(seed)
    gaps = []
    for _ in range(draws):
        sample = pair[stationary_bootstrap_indices(len(pair), 21, rng)]
        s = sample.mean(axis=0) / sample.std(axis=0)
        gaps.append((s[0] - s[1]) * np.sqrt(252))
    low, high = np.percentile(gaps, [5, 95])
    return {"gap": round(sharpe(a) - sharpe(b), 3), "low90": round(float(low), 3),
            "high90": round(float(high), 3), "chance_better": round(float(np.mean(np.array(gaps) > 0)), 3)}


def run_set(returns: pd.DataFrame, cash: pd.Series, base: pd.Series, cost_bps: float,
            turnover_limit: float, shifts: int) -> Dict[str, Any]:
    """Every rule on one group of strategies."""
    table = returns[base.index]
    over_cash = table.sub(cash, axis=0)
    days = week_ends(table.index, MIN_HISTORY)
    index = table.index[days[0] + 1:]
    values, bills = table.to_numpy(), cash.to_numpy()
    books: Dict[str, pd.Series] = {}
    report: Dict[str, Any] = {}
    paths: Dict[str, np.ndarray] = {}
    for name, rule in allocation.RULES.items():
        paths[name] = weight_path(over_cash, base, rule, days, turnover_limit)
        daily, turnover = book_returns(values, bills, days, paths[name], cost_bps)
        books[name] = pd.Series(daily, index=index)
        report[name] = {p: stats(books[name][s], cash) for p, s in PERIODS.items()}
        report[name].update(turnover=round(turnover, 2),
                            invested=round(float(paths[name].sum(axis=1).mean()), 3))
        stress, _ = book_returns(values, bills, days, paths[name], cost_bps * 4)
        report[name]["sharpe_4x_cost"] = round(sharpe(stress - bills[days[0] + 1:]), 3)

    excess = pd.DataFrame(books).sub(cash.reindex(index), axis=0)
    rng = np.random.default_rng(0)
    offsets = rng.integers(26, max(27, len(days) - 26), shifts)
    for name in allocation.RULES:
        if name == "fixed":
            continue
        for period, part in PERIODS.items():
            report[name][f"vs_fixed_{period}"] = sharpe_gap(excess[name][part], excess["fixed"][part])
        own = sharpe(excess[name])
        null = [sharpe(book_returns(values, bills, days, np.roll(paths[name], k, axis=0), cost_bps)[0]
                       - bills[days[0] + 1:]) for k in offsets]
        report[name]["timing_pct"] = round(float(np.mean(np.array(null) < own) * 100), 1)
    chosen = max((n for n in report if n != "fixed"), key=lambda n: report[n]["design"]["sharpe"])
    return {"n_strategies": len(base), "start": str(index[0].date()), "rules": report,
            "best_on_design": chosen, "its_holdout_gap": report[chosen]["vs_fixed_holdout"],
            "pbo": round(float(pbo_cscv(excess.to_numpy())["pbo"]), 3)}


def main(argv: Optional[List[str]] = None) -> int:
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    ap.add_argument("--lab", required=True, help="output directory of strategy_lab.py")
    ap.add_argument("--cost-bps", type=float, default=5.0, help="cost per side of moving capital")
    ap.add_argument("--turnover-limit", type=float, default=0.20, help="capital moved per week")
    ap.add_argument("--shifts", type=int, default=200, help="time-shifted weight paths per rule")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    returns = pd.read_csv(os.path.join(a.lab, "daily_returns.csv"), index_col=0, parse_dates=True)
    cash = pd.read_csv(os.path.join(a.lab, "cash.csv"), index_col=0, parse_dates=True).iloc[:, 0]
    cash = cash.reindex(returns.index).fillna(0.0)
    report = {name: run_set(returns, cash, base, a.cost_bps, a.turnover_limit, a.shifts)
              for name, base in sleeve_sets(list(returns.columns)).items()}
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "allocation.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
