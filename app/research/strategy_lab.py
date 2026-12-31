#!/usr/bin/env python3
"""Strategy lab: known building blocks, one protocol, honest statistics.

Protocol (fixed before any result was seen)
-------------------------------------------
* Every rule uses textbook parameters. Nothing is optimized per stock.
* DESIGN window: first scorable day to 2021-12-31. HOLDOUT: 2022-01-01 on.
  Choices are made on DESIGN; HOLDOUT is reported for all variants so nothing
  is hidden. The momentum family was studied on these years in November 2026,
  so for it HOLDOUT is not a clean test.
* Every variant run counts as a trial in the Deflated Sharpe Ratio and in the
  Probability of Backtest Overfitting.
* Stock-picking rules are compared with the same rule on SHUFFLED scores (each
  stock is given another stock's score history), which keeps turnover, number
  of holdings and exposure alike and removes only the information.
* Rebalance-day luck: each periodic rule runs on several decision days; the
  headline is the average book across them, the spread is reported.
* Sharpe ratios and alphas are measured above the T-bill return (BIL). ETF
  rules hold BIL with uninvested money; stock rules earn nothing on it.
* Decide at the close, trade at the next open. Costs per side: 5 bps headline,
  10 and 20 bps as stress.

Read-only: needs a price panel, places no orders.

    python app/research/strategy_lab.py --stocks panel_sp500_pit.pkl --etf panel_etf.pkl --out out/
"""
import argparse
import json
import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # noqa: E402

from evaluation.metrics import (  # noqa: E402
    annualised_return, annualised_vol, bootstrap_sharpe_ci, deflated_sharpe, equity_curve,
    max_drawdown, pbo_cscv, sharpe)
from quant import policies, signals  # noqa: E402
from quant.simulator import SimResult, simulate  # noqa: E402
from strategies.momentum_rank_signal import backtest_scores, rule_positions  # noqa: E402

logger = logging.getLogger("strategy_lab")
SPLIT = pd.Timestamp("2022-01-01")
WARMUP = 273
ASSET_CLASSES = ["SPY", "QQQ", "IWM", "EFA", "EEM", "VNQ", "TLT", "IEF", "LQD", "HYG", "GLD", "DBC"]
DUAL_CORE = ["SPY", "QQQ", "IWM", "EFA", "EEM", "VNQ", "TLT", "GLD", "DBC"]
# Whole-account mixes of the daily returns above, declared before the second run.
BLENDS = {
    "mix_rotation75_live5_25": {"etf_rotation": 0.75, "live_sharpe_top5_W": 0.25},
    "mix_rotation75_live20_25": {"etf_rotation": 0.75, "live_sharpe_top20_W": 0.25},
    "mix_rotation50_live20_50": {"etf_rotation": 0.50, "live_sharpe_top20_W": 0.50},
}
CASH = "BIL"
SECTORS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def alpha_beta(returns: pd.Series, bench: pd.Series, lags: int = 5) -> Dict[str, float]:
    """Annual alpha, beta and the Newey-West t-statistic of alpha."""
    both = pd.DataFrame({"y": returns, "x": bench}).dropna()
    y, x = both.iloc[:, 0].to_numpy(), both.iloc[:, 1].to_numpy()
    design = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    scores = design * (y - design @ coef)[:, None]
    meat = scores.T @ scores
    for lag in range(1, lags + 1):
        gamma = scores[lag:].T @ scores[:-lag]
        meat += (1 - lag / (lags + 1)) * (gamma + gamma.T)
    bread = np.linalg.inv(design.T @ design)
    se = np.sqrt((bread @ meat @ bread)[0, 0])
    return {"alpha": float(coef[0] * 252), "beta": float(coef[1]), "alpha_t": float(coef[0] / se)}


def describe(returns: pd.Series, bench: pd.Series, cash: pd.Series) -> Dict[str, float]:
    """Headline statistics; Sharpe, alpha and beta are measured above cash."""
    r = returns.dropna()
    over = r - cash.reindex(r.index)
    out = {"cagr": annualised_return(r), "vol": annualised_vol(r), "sharpe": sharpe(over),
           "max_dd": max_drawdown(equity_curve(r))}
    out.update(alpha_beta(over, bench - cash.reindex(bench.index)))
    return {k: round(float(v), 4) for k, v in out.items()}


def trade_stats(results: List[SimResult]) -> Dict[str, float]:
    """Per-trade win rate, mean and spread, pooled over decision days."""
    r = np.array([t["return"] for s in results for t in s.trades])
    if not len(r):
        return {"trades": 0}
    return {"trades": round(len(r) / len(results)), "win_rate": round(float((r > 0).mean()), 4),
            "mean_return": round(float(r.mean()), 5), "std_return": round(float(r.std()), 5)}


def null_comparison(books: List[pd.Series], null: List[pd.Series], part: slice) -> Dict[str, float]:
    """Where a rule's Sharpe falls among the same rule on shuffled scores.

    ``books`` holds one return series per decision day, ``null`` one single-day
    book per shuffle. The rule is judged by its average SINGLE-day Sharpe: the
    averaged book is more diversified than any null book, which alone would
    lift its Sharpe above them.
    """
    dist = np.array([sharpe(x[part]) for x in null])
    own = float(np.mean([sharpe(b[part]) for b in books]))
    return {"pct": round(float((dist < own).mean() * 100), 1),
            "sharpe": round(float(np.median(dist)), 2)}


# ---------------------------------------------------------------------------
# Variants: name -> function(offset, shuffle seed) -> target table
# ---------------------------------------------------------------------------

def shuffled(score: pd.DataFrame, seed: Optional[int]) -> pd.DataFrame:
    """Give each stock another stock's score history (None = leave as is)."""
    if seed is None:
        return score
    order = np.random.default_rng(seed).permutation(score.shape[1])
    return pd.DataFrame(score.to_numpy()[:, order], index=score.index, columns=score.columns)


def stock_variants(panel: Dict[str, pd.DataFrame], start: int) -> Dict[str, Dict[str, Any]]:
    """Cross-sectional stock rules on a point-in-time universe."""
    close, member = panel["close"], panel["member"]
    spy = close["SPY"]
    index = close.index
    risk_on = (spy > spy.rolling(200).mean()).astype(float)
    # Shares an index slot with others only while it trades and has a score.
    alive = member & close.notna()

    scores = {
        "mom12_1": signals.momentum(close),
        "mom_riskadj": signals.risk_adjusted_momentum(close),
        "live_sharpe": backtest_scores(close, rule_positions(close, 50), 252, 21, 5.0, 40),
        "lowvol": -signals.realized_vol(close, 252),
    }
    variants: Dict[str, Dict[str, Any]] = {}

    def ranked(name: str, score: str, freq: str, rule: policies.RankRule, trend_gate: bool = False):
        gate = alive & (close > signals.sma(close, 50)) if trend_gate else alive

        def build(offset: int, seed: Optional[int]) -> pd.DataFrame:
            return policies.rank_targets(shuffled(scores[score], seed), gate,
                                         policies.rebalance_days(index, freq, offset), rule, start)
        variants[name] = {"build": build, "offsets": range(5) if freq == "W" else range(0, 20, 4),
                          "band": 0.1, "null": True}

    top5 = policies.RankRule(5, 20)
    top20 = policies.RankRule(20, 40)
    ranked("live_sharpe_top5_W", "live_sharpe", "W", top5)
    ranked("live_sharpe_top20_W", "live_sharpe", "W", top20)
    ranked("mom12_1_top20_M", "mom12_1", "M", top20)
    ranked("mom_riskadj_top20_M", "mom_riskadj", "M", top20)
    ranked("mom_riskadj_top20_M_spy200", "mom_riskadj", "M", replace(top20, exposure=risk_on))
    ranked("mom_riskadj_top50_M", "mom_riskadj", "M", policies.RankRule(50, 100))
    ranked("lowvol_top20_M", "lowvol", "M", top20)

    rsi2, long_avg, short_avg = signals.rsi(close, 2), signals.sma(close, 200), signals.sma(close, 5)

    def dip(gate_market: bool, slots: int):
        def build(_offset: int, seed: Optional[int]) -> pd.DataFrame:
            entry = (100 - rsi2).where((rsi2 < 5) & (close > long_avg))
            if gate_market:
                entry = entry.where(risk_on > 0, axis=0)
            # Null: a stock is traded on another stock's entry AND exit dates, so
            # timing, holding periods and costs match and only the link is lost.
            leave = shuffled((close > short_avg).astype(float), seed) > 0
            entry = shuffled(entry, seed).where(alive)
            return policies.slot_targets(entry, leave, slots, 10, start)
        return build
    variants["dip_rsi2_10slots"] = {"build": dip(False, 10), "offsets": [0], "band": 0, "null": True}
    variants["dip_rsi2_10slots_spy200"] = {"build": dip(True, 10), "offsets": [0], "band": 0, "null": True}
    variants["dip_rsi2_20slots_spy200"] = {"build": dip(True, 20), "offsets": [0], "band": 0, "null": True}
    return variants


def etf_variants(panel: Dict[str, pd.DataFrame], start: int) -> Dict[str, Dict[str, Any]]:
    """Asset-class and index rules on liquid ETFs."""
    close = panel["close"]
    index = close.index
    variants: Dict[str, Dict[str, Any]] = {}

    def widen(table: pd.DataFrame) -> pd.DataFrame:
        return table.reindex(columns=close.columns)

    def monthly(name: str, assets: List[str], rule: Callable[[pd.DataFrame], pd.Series]):
        """``rule`` maps recent closes of ``assets`` to weights; the rest goes to T-bills."""
        assets = [x for x in assets if x in close]

        def build(offset: int, seed: Optional[int]) -> pd.DataFrame:
            source = close[assets]
            if seed is not None:  # the rule reads another asset's prices
                source = shuffled(source, seed)
            return widen(policies.weight_targets(
                source.assign(**{CASH: np.nan}), policies.rebalance_days(index, "M", offset),
                lambda c: policies.park_cash(rule(c[assets]), CASH), start=start))
        variants[name] = {"build": build, "offsets": range(0, 20, 4), "band": 0.2, "null": True}

    monthly("trend_asset_classes", ASSET_CLASSES, policies.trend_weights)
    monthly("trend_sectors", SECTORS, policies.trend_weights)
    monthly("dual_momentum_top3", DUAL_CORE, policies.dual_momentum_weights)
    monthly("sector_momentum_top3", SECTORS, policies.dual_momentum_weights)
    monthly("etf_rotation", ASSET_CLASSES,
            lambda c: policies.rotation_weights(c, c.columns, [x for x in DUAL_CORE if x in c]))

    core = close[["SPY", "QQQ"]]
    rsi2 = signals.rsi(core, 2)

    def index_dip(_offset: int, _seed: Optional[int]) -> pd.DataFrame:
        entry = (100 - rsi2).where((rsi2 < 10) & (core > signals.sma(core, 200)))
        return widen(policies.slot_targets(entry, core > signals.sma(core, 5), 2, 10, start))
    variants["index_dip_rsi2"] = {"build": index_dip, "offsets": [0], "band": 0}

    def spy_trend(_offset: int, _seed: Optional[int]) -> pd.DataFrame:
        on = (close["SPY"] > signals.sma(close, 200)["SPY"]).astype(float)
        table = pd.DataFrame(np.nan, index=index, columns=close.columns)
        table["SPY"] = on.where(on.diff().fillna(1) != 0)
        table.iloc[start, table.columns.get_loc("SPY")] = on.iloc[start]
        return table
    variants["spy_200dma"] = {"build": spy_trend, "offsets": [0], "band": 0}
    return variants


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

_STATE: Dict[str, Any] = {}


def _load(path: str, kind: str, start_date: Optional[str]) -> None:
    panel = pd.read_pickle(path)
    panel = {k: v.sort_index() for k, v in panel.items()}
    if kind == "stocks":
        panel["member"] = panel["member"].reindex_like(panel["close"]).fillna(False).astype(bool)
    start = WARMUP
    if start_date:
        start = max(start, int(panel["close"].index.searchsorted(pd.Timestamp(start_date))))
    make: Callable = stock_variants if kind == "stocks" else etf_variants
    _STATE.update(panel=panel, start=start, variants=make(panel, start))


def _run(job) -> Dict[str, Any]:
    name, seed, cost = job
    spec, panel = _STATE["variants"][name], _STATE["panel"]
    offsets = list(spec["offsets"])
    if seed is not None:
        offsets = [offsets[seed % len(offsets)]]
    sims = [simulate(spec["build"](o, seed), panel["open"], panel["close"], cost_bps=cost,
                     band=spec["band"], start=_STATE["start"]) for o in offsets]
    book = pd.concat([s.returns for s in sims], axis=1).mean(axis=1)
    return {"name": name, "seed": seed, "cost": cost, "returns": book, "books": [s.returns for s in sims],
            "turnover": float(np.mean([s.turnover for s in sims])),
            "exposure": float(np.mean([s.exposure for s in sims])), "trades": trade_stats(sims)}


PERIODS = {"full": slice(None), "design": slice(None, SPLIT - pd.Timedelta(days=1)),
           "holdout": slice(SPLIT, None)}


def summarize(returns: pd.Series, spy: pd.Series, cash: pd.Series) -> Dict[str, Any]:
    """Statistics by period and year of one daily return series."""
    row: Dict[str, Any] = {p: describe(returns[s], spy, cash) for p, s in PERIODS.items()
                           if len(returns[s]) > 60}
    row["by_year"] = {str(y): round(annualised_return(g, periods=len(g)), 3)
                      for y, g in returns.groupby(returns.index.year)}
    row["sharpe_ci90"] = [round(v, 2) for v in bootstrap_sharpe_ci(
        returns - cash.reindex(returns.index), confidence=0.90)]
    return row


def run_panel(path: str, kind: str, nulls: int, workers: int, start_date: Optional[str],
              cash: pd.Series) -> Dict[str, Any]:
    """Run every variant on one panel; returns summaries and daily returns."""
    _load(path, kind, start_date)
    names = list(_STATE["variants"])
    jobs = [(n, None, c) for n in names for c in (5.0, 10.0, 20.0)]
    jobs += [(n, s, 5.0) for n in names if _STATE["variants"][n].get("null") for s in range(nulls)]
    with ProcessPoolExecutor(workers, initializer=_load, initargs=(path, kind, start_date)) as pool:
        done = list(pool.map(_run, jobs, chunksize=4))
    spy = signals.daily_returns(_STATE["panel"]["close"][["SPY"]])["SPY"].iloc[_STATE["start"] + 1:]

    def over(r: pd.Series) -> pd.Series:
        return r - cash.reindex(r.index)

    out: Dict[str, Any] = {"SPY": summarize(spy, spy, cash)}
    returns: Dict[str, pd.Series] = {"SPY": spy}
    for name in names:
        runs = [d for d in done if d["name"] == name]
        by_cost = {d["cost"]: d for d in runs if d["seed"] is None}
        d = by_cost[5.0]
        returns[name] = d["returns"]
        row = summarize(d["returns"], spy, cash)
        row.update({"turnover": round(d["turnover"], 2), "exposure": round(d["exposure"], 3),
                    "trades": d["trades"],
                    "decision_day_sharpes": [round(sharpe(over(b)), 2) for b in d["books"]],
                    "sharpe_by_cost": {str(c): round(sharpe(over(x["returns"])), 2) for c, x in by_cost.items()}})
        null = [over(x["returns"]) for x in runs if x["seed"] is not None]
        for label, part in PERIODS.items() if null else ():
            compared = null_comparison([over(b) for b in d["books"]], null, part)
            row[f"null_pct_{label}"], row[f"null_sharpe_{label}"] = compared["pct"], compared["sharpe"]
        out[name] = row
    return {"summary": out, "returns": pd.DataFrame(returns)}


def overfitting(returns: pd.DataFrame) -> Dict[str, Any]:
    """Deflated Sharpe of each variant and PBO, counting every variant as a trial."""
    table = returns.drop(columns="SPY").dropna()
    trials = [sharpe(table[c]) for c in table]
    return {"n_trials": len(trials), "pbo": round(float(pbo_cscv(table.to_numpy())["pbo"]), 3),
            "deflated_sharpe": {c: round(float(deflated_sharpe(table[c], trials)), 3) for c in table}}


def main(argv: Optional[List[str]] = None) -> int:
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stocks", help="point-in-time stock panel (needs 'member')")
    ap.add_argument("--etf", required=True, help="ETF panel (also supplies the T-bill return)")
    ap.add_argument("--start", help="first decision date (default: after warm-up)")
    ap.add_argument("--nulls", type=int, default=100, help="shuffled-score runs per stock rule")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    os.makedirs(a.out, exist_ok=True)
    bills = pd.read_pickle(a.etf)["close"][[CASH]].sort_index()
    cash = signals.daily_returns(bills)[CASH].fillna(0.0)
    report: Dict[str, Any] = {}
    frames: List[pd.DataFrame] = []
    for kind, path in (("stocks", a.stocks), ("etf", a.etf)):
        if path:
            res = run_panel(path, kind, a.nulls, a.workers, a.start, cash)
            report[kind] = res["summary"]
            frames.append(res["returns"] if not frames else res["returns"].drop(columns="SPY"))
    returns = pd.concat(frames, axis=1).dropna()
    report["blends"] = {}
    for name, parts in BLENDS.items():
        if set(parts) <= set(returns):
            returns[name] = sum(w * returns[p] for p, w in parts.items())
            report["blends"][name] = summarize(returns[name], returns["SPY"], cash)
    report["overfitting"] = overfitting(returns.sub(cash.reindex(returns.index), axis=0))
    report["correlation"] = returns.corr().round(2).to_dict()
    returns.to_csv(os.path.join(a.out, "daily_returns.csv"))
    with open(os.path.join(a.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    logger.info("Wrote %s", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
