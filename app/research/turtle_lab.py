#!/usr/bin/env python3
"""Turtle lab: the original Turtle rules and variations, judged against SPY.

The grid was declared before it was run and every cell is reported, so the
question is not "does the best one win" but "how many do, and is that more than
luck would give". The rules and the fill assumptions are in ``quant.breakout``.

Markets: SPY alone, twelve asset-class ETFs, nine sector ETFs, and S&P 500
stocks with point-in-time membership. No leverage unless a variant says so.

    python app/research/turtle_lab.py --etf panel_etf_long.pkl --stocks panel_sp500_pit.pkl \\
        --start 2020-01-01 --out out/turtle
"""
import argparse
import itertools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # noqa: E402

from evaluation.metrics import deflated_sharpe, pbo_cscv, sharpe  # noqa: E402
from quant.breakout import TurtleRule, simulate_turtle  # noqa: E402
from research.allocation_lab import sharpe_gap  # noqa: E402
from research.strategy_lab import ASSET_CLASSES, SECTORS, describe  # noqa: E402
from research.strategy_library import CASH  # noqa: E402

SYSTEMS = {
    "S1": TurtleRule(entry_days=20, exit_days=10, skip_after_winner=True),
    "S1_unfiltered": TurtleRule(entry_days=20, exit_days=10),
    "S2": TurtleRule(entry_days=55, exit_days=20),
    "slow": TurtleRule(entry_days=100, exit_days=50),
}


def grid() -> Dict[str, TurtleRule]:
    """Every variation: a full grid plus one-at-a-time changes to System 2."""
    out: Dict[str, TurtleRule] = {}
    for (system, rule), short, units, risk in itertools.product(
            SYSTEMS.items(), (False, True), (1, 4), (0.005, 0.01)):
        name = f"{system}_{'longshort' if short else 'long'}_{units}u_{risk:.1%}"
        out[name] = replace(rule, allow_short=short, max_units=units, risk=risk)
    base = SYSTEMS["S2"]
    out.update({
        "S2_long_4u_1.0%_stop1N": replace(base, stop_n=1.0),
        "S2_long_4u_1.0%_stop3N": replace(base, stop_n=3.0),
        "S2_long_4u_1.0%_nostop": replace(base, stop_n=0.0),
        "S2_long_4u_1.0%_trend200": replace(base, trend_days=200),
        "S2_long_4u_0.25%": replace(base, risk=0.0025),
        "S2_long_4u_2.0%": replace(base, risk=0.02),
        "S2_long_4u_1.0%_2x": replace(base, max_gross=2.0),
        "S2_longshort_4u_1.0%_2x": replace(base, max_gross=2.0, allow_short=True),
    })
    return out


_STATE: Dict[str, Any] = {}


def _load(etf: str, stocks: Optional[str], start: str) -> None:
    fields = ("open", "high", "low", "close")
    panel = {k: v.sort_index() for k, v in pd.read_pickle(etf).items()}
    markets = {"SPY": ["SPY"], "asset_classes": ASSET_CLASSES, "sectors": SECTORS}
    books = {name: ({f: panel[f][[c for c in cols if c in panel[f]]] for f in fields}, None)
             for name, cols in markets.items()}
    if stocks:
        raw = {k: v.sort_index() for k, v in pd.read_pickle(stocks).items()}
        member = raw["member"].reindex_like(raw["close"]).fillna(False).astype(bool)
        # Membership plus a year of history is needed before a stock can matter.
        names = [c for c in raw["close"] if c != "SPY" and member[c].loc[start:].any()]
        books["stocks"] = ({f: raw[f][names] for f in fields}, member[names])
    _STATE.update(books=books, start=start,
                  cash=panel["close"][CASH].pct_change(fill_method=None).fillna(0.0),
                  spy=panel["close"]["SPY"].pct_change(fill_method=None))


def _run(job: Tuple[str, str, float]) -> Dict[str, Any]:
    market, name, cost = job
    panel, member = _STATE["books"][market]
    first = int(panel["close"].index.searchsorted(pd.Timestamp(_STATE["start"])))
    result = simulate_turtle(panel, grid()[name], start=first, cost_bps=cost,
                             cash_yield=_STATE["cash"], member=member)
    gains = np.array([t["return"] for t in result.trades])
    return {"job": job, "returns": result.returns, "exposure": result.exposure,
            "turnover": result.turnover, "trades": len(gains),
            "win_rate": float((gains > 0).mean()) if len(gains) else None}


def _summary(run: Dict[str, Any], stress: Dict[str, Any], spy: pd.Series, cash: pd.Series) -> Dict[str, Any]:
    r = run["returns"]
    over, bench = r - cash.reindex(r.index), spy.reindex(r.index) - cash.reindex(r.index)
    row = describe(r, spy, cash)
    row.update(exposure=round(run["exposure"], 2), turnover=round(run["turnover"], 1),
               trades=run["trades"], win_rate=run["win_rate"] and round(run["win_rate"], 3),
               sharpe_20bps=round(sharpe(stress["returns"] - cash.reindex(r.index)), 3),
               vs_spy=sharpe_gap(over, bench, draws=500))
    return row


def main(argv: Optional[List[str]] = None) -> int:
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    ap.add_argument("--etf", required=True)
    ap.add_argument("--stocks")
    ap.add_argument("--start", required=True, help="first trading day of the test")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    _load(a.etf, a.stocks, a.start)
    names, spy, cash = list(grid()), _STATE["spy"], _STATE["cash"]
    jobs = [(m, n, c) for m in _STATE["books"] for n in names for c in (5.0, 20.0)]
    with ProcessPoolExecutor(a.workers, initializer=_load, initargs=(a.etf, a.stocks, a.start)) as pool:
        done = {r["job"]: r for r in pool.map(_run, jobs, chunksize=2)}
    returns = pd.DataFrame({f"{m}/{n}": done[(m, n, 5.0)]["returns"]
                            for m in _STATE["books"] for n in names}).dropna()
    window = spy.reindex(returns.index)
    report: Dict[str, Any] = {"start": str(returns.index[0].date()), "end": str(returns.index[-1].date()),
                              "SPY": describe(window, window, cash), "variants": {}, "markets": {}}
    for m, n in itertools.product(_STATE["books"], names):
        report["variants"][f"{m}/{n}"] = _summary(done[(m, n, 5.0)], done[(m, n, 20.0)], spy, cash)
    benchmark = report["SPY"]
    for market in _STATE["books"]:
        rows = [v for k, v in report["variants"].items() if k.startswith(market + "/")]
        report["markets"][market] = {
            "variants": len(rows),
            "beat_spy_return": sum(v["cagr"] > benchmark["cagr"] for v in rows),
            "beat_spy_sharpe": sum(v["sharpe"] > benchmark["sharpe"] for v in rows),
            "median_cagr": round(float(np.median([v["cagr"] for v in rows])), 4),
            "median_sharpe": round(float(np.median([v["sharpe"] for v in rows])), 3),
            "median_max_dd": round(float(np.median([v["max_dd"] for v in rows])), 4)}
    over = returns.sub(cash.reindex(returns.index), axis=0)
    trials = [sharpe(over[c]) for c in over]
    best = over.columns[int(np.argmax(trials))]
    report["overfitting"] = {"n_trials": len(trials), "pbo": round(float(pbo_cscv(over.to_numpy())["pbo"]), 3),
                             "best": best, "best_deflated_sharpe": round(float(deflated_sharpe(over[best], trials)), 3)}
    os.makedirs(a.out, exist_ok=True)
    returns.to_csv(os.path.join(a.out, "turtle_returns.csv"))
    with open(os.path.join(a.out, "turtle.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
