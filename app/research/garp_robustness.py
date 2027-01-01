#!/usr/bin/env python3
"""
GARP robustness study: does any version of garp_rank_backtest.py earn alpha
that survives new periods, realistic costs and the number of versions tried?

Protocol (written before the grid was run)
------------------------------------------
Starting point: pe_3y value + EPS growth, top 20, month-end rebalance, weekly
hard exits, 5 bps per side. It was picked because it looked best over the whole
2016-2026 sample, so its own full-sample result is not out-of-sample evidence.

Grid (192 configurations, all reported):
  value     pe, pe_3y, pe_rel, peg
  growth    eps, revenue
  size      10, 20, 50 names
  rebalance every 2 weeks, monthly, quarterly, half-yearly
  exits     weekly hard exits, or none between rebalances

Each configuration runs on several start phases (for example the three
possible quarterly cycles) and the headline is the average book, so a lucky
rebalance day cannot carry a result. The original month-end-only schedule is
tested as a second family.

Tests:
  * Alpha: daily returns above T-bills regressed on SPY above T-bills, with
    Newey-West errors. Also against Fama-French five factors plus momentum.
  * Many tries: a stationary bootstrap of the largest t-statistic in the grid.
    It resamples days for all configurations together, so it allows for how
    similar they are. "Statistically meaningful" = adjusted p < 0.05.
  * Split: pick the best configuration in one half, score it in the other.
  * Walk-forward: every January pick the best configuration on past data only
    (at least 3.5 years), hold it for the year, join the unseen years.
  * Random picks from the same basket under the same rules, by half.

Costs per side: half-spread by liquidity tier plus square-root market impact
(headline, for a --capital account), and flat 0 / 5 / 10 / 20 / 50 bps. The
spread tiers are assumptions, not measurements; the flat levels bracket them.

Read-only: uses the caches written by garp_rank_backtest.py (run that first)
and Ken French's daily factor files. Places no orders.

    python app/research/garp_robustness.py --factors-dir ff/ --out out/
"""
import argparse
import glob
import json
import logging
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # noqa: E402
sys.path.insert(0, HERE)  # noqa: E402

import garp_rank_backtest as garp  # noqa: E402

logger = logging.getLogger("garp_robustness")

VALUES = ("pe", "pe_3y", "pe_rel", "peg")
GROWTHS = ("eps", "revenue")
SIZES = (10, 20, 50)
FREQS = ("2W", "M", "Q", "H")
EXITS = ("weekly", "none")
DAY_OFFSETS = (0, 5, 10, 15)       # monthly phases, sessions after month end
FLAT_COSTS = (0.0, 5.0, 10.0, 20.0, 50.0)
HEADLINE = "tiered"
BASE = ("pe_3y", "eps", 20, "M", "weekly")
SPLIT = pd.Timestamp("2021-10-01")
FIRST_OOS_YEAR = 2020
SWITCH_COST = 0.002                # both sides of a full change of portfolio
# Half-spread by 63-day median dollar volume (floor in $, bps). Assumption.
SPREAD_TIERS = ((1e9, 1.0), (2e8, 2.0), (5e7, 4.0), (0.0, 8.0))
OPEN_MULT = 2.0                    # spreads are wider at the opening trade


class Config(NamedTuple):
    """One strategy version."""
    value: str
    growth: str
    top_n: int
    freq: str
    exits: str

    @property
    def label(self) -> str:
        """Short unique name."""
        return f"{self.value}/{self.growth}/top{self.top_n}/{self.freq}/{self.exits}"


GRID = [Config(*c) for c in product(VALUES, GROWTHS, SIZES, FREQS, EXITS)]


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def load_inputs(cache_dir: str, end: str) -> Dict[str, Any]:
    """Inputs of garp_rank_backtest.py with its default settings, plus the
    volume and volatility that the cost model needs. Kept in one pickle so
    worker processes can load it quickly."""
    path = os.path.join(cache_dir, f"robustness_inputs_{end}.pkl")
    if os.path.exists(path):
        return pd.read_pickle(path)
    garp.CACHE_DIR = cache_dir
    args = garp.parse_args(["--end", end])
    inp = garp.load_inputs(args)
    uni, start = list(inp.member.columns), pd.Timestamp(args.test_start)
    close = inp.close_all[uni]
    stamp = pd.Timestamp(end).strftime("%Y%m%d")
    volume = pd.read_pickle(glob.glob(os.path.join(cache_dir, f"panel_all_*_{stamp}_all.pkl"))[0])["volume"][uni]
    dollar = (close * volume).rolling(63, min_periods=20).median()
    sigma = close.pct_change(fill_method=None).rolling(63, min_periods=20).std()
    out = {"open": inp.open_all.loc[start:, uni], "close": close.loc[start:],
           "spy": inp.close_all["SPY"].loc[start:], "member": inp.member, "fund": inp.fund,
           "sic": inp.sic, "splits": inp.splits, "raw": inp.raw_close,
           # known at the decision close, one session before the trade
           "dollar": dollar.shift(1).loc[start:], "sigma": sigma.shift(1).loc[start:]}
    pd.to_pickle(out, path)
    return out


def load_factors(folder: str, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Daily Fama-French five factors, momentum and T-bill return (fractions).
    The T-bill rate is carried forward past the last published month."""
    def read(pattern: str) -> pd.DataFrame:
        with open(glob.glob(os.path.join(folder, pattern))[0], encoding="latin-1") as f:
            lines = f.read().splitlines()
        head = next(i for i, x in enumerate(lines) if x.startswith(","))
        rows = [x.split(",") for x in lines[head + 1:] if re.match(r"\s*\d{8},", x)]
        df = pd.DataFrame(rows, columns=["date"] + [c.strip() for c in lines[head].split(",")[1:]])
        df.index = pd.to_datetime(df.pop("date").str.strip())
        df = df.astype(float)
        return df.where(df > -99) / 100
    both = read("*5_Factors*daily.csv").join(read("*Momentum*daily.csv").rename(columns=str.title))
    out = both.reindex(index)
    out["RF"] = out["RF"].ffill()
    return out


# ---------------------------------------------------------------------------
# Costs
# ---------------------------------------------------------------------------

@dataclass
class Costs:
    """Cost per side as a fraction of the traded amount."""
    flat_bps: Optional[float] = None
    spread: Optional[np.ndarray] = None   # half-spread per session x symbol
    dollar: Optional[np.ndarray] = None
    sigma: Optional[np.ndarray] = None

    @classmethod
    def tiered(cls, dollar: pd.DataFrame, sigma: pd.DataFrame) -> "Costs":
        """Half-spread by liquidity plus one daily sigma x sqrt(order / volume)."""
        adv = dollar.to_numpy()
        spread = np.full(adv.shape, SPREAD_TIERS[-1][1])
        for floor, bps in reversed(SPREAD_TIERS):
            spread[adv >= floor] = bps
        return cls(None, spread * OPEN_MULT / 1e4, adv, sigma.to_numpy())

    def rate(self, i: int, j: int, notional: float) -> float:
        """Cost of trading ``notional`` dollars of symbol j at session i."""
        if self.flat_bps is not None:
            return self.flat_bps / 1e4
        adv, sig = self.dollar[i, j], self.sigma[i, j]
        impact = sig * np.sqrt(notional / adv) if adv > 0 and np.isfinite(sig) else 0.005
        return float(self.spread[i, j] + impact)


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------

@dataclass
class Signal:
    """Signals as arrays, one row per decision date."""
    row: Dict[int, int]        # session position -> row
    score: np.ndarray          # NaN outside the basket
    leave: np.ndarray          # True where a hard exit applies

    @classmethod
    def from_frames(cls, frames: Dict[pd.Timestamp, pd.DataFrame], dates: pd.DatetimeIndex,
                    symbols: Sequence[str]) -> "Signal":
        """Convert the output of garp.build_signal_frames."""
        col = {s: j for j, s in enumerate(symbols)}
        score = np.full((len(frames), len(symbols)), np.nan)
        leave = np.zeros(score.shape, dtype=bool)
        row = {}
        for k, (d, f) in enumerate(frames.items()):
            row[dates.get_loc(d)] = k
            j = np.array([col[s] for s in f.index])
            score[k, j] = f["score"].where(f["in_basket"]).to_numpy(dtype=float)
            leave[k, j] = f["status"].isin(garp.HARD_EXIT).to_numpy()
        return cls(row, score, leave)


class Result(NamedTuple):
    """One simulated book."""
    returns: np.ndarray
    turnover: float     # one-way, per year
    invested: float     # average share of equity in stocks
    cost: float         # paid per year, share of average equity
    data_ends: int      # holdings closed because their prices stopped


def simulate(px_open: np.ndarray, px_close: np.ndarray, px_ff: np.ndarray, sig: Signal,
             rebal: Sequence[int], checks: Sequence[int], top_n: int, costs: Costs,
             capital: float, rng: Optional[np.random.Generator] = None) -> Result:
    """Same rules as garp.Sim.run (tests compare the two), on arrays.

    Decisions at session i trade at the open of i + 1. With ``rng`` the names
    are drawn at random from the basket instead of by score."""
    n = len(px_close)
    finite = np.isfinite(px_close)
    last = np.where(finite.any(0), n - 1 - finite[::-1].argmax(0), -1)
    events = {i + 1: False for i in checks if i + 1 < n}
    events.update({i + 1: True for i in rebal if i + 1 < n})
    cash, traded, paid, ends = capital, 0.0, 0.0, 0
    pos: Dict[int, float] = {}
    equity, stock = np.empty(n), np.zeros(n)

    def sell_all(i: int, j: int, px: float) -> None:
        nonlocal cash, traded, paid
        amount = pos.pop(j) * px
        fee = amount * costs.rate(i, j, amount)
        cash += amount - fee
        traded += amount
        paid += fee

    def exit_price(i: int, j: int) -> float:
        return px_open[i, j] if np.isfinite(px_open[i, j]) else px_ff[i - 1, j]

    def rebalance(i: int, scores: np.ndarray) -> None:
        nonlocal cash, traded, paid
        names = np.flatnonzero(np.isfinite(scores) & np.isfinite(px_open[i]))
        if rng is None:
            names = names[np.argsort(-scores[names], kind="stable")][:top_n]
        else:
            names = rng.choice(names, size=min(top_n, len(names)), replace=False)
        target = [int(j) for j in names]
        for j in [j for j in pos if j not in set(target)]:
            sell_all(i, j, exit_price(i, j))
        slot = (cash + sum(q * px_open[i, j] for j, q in pos.items())) / top_n
        held = sorted((j for j in target if j in pos), key=lambda j: slot - pos[j] * px_open[i, j])
        for j in held + [j for j in target if j not in pos]:
            px = px_open[i, j]
            delta = slot / px - pos.get(j, 0.0)
            rate = costs.rate(i, j, abs(delta) * px)
            if delta > 0:
                delta = min(delta, cash / (px * (1 + rate)))
            amount = abs(delta) * px
            if amount < 1e-6:
                continue
            cash -= delta * px + amount * rate
            traded += amount
            paid += amount * rate
            pos[j] = pos.get(j, 0.0) + delta

    i = 0
    stops = sorted(set(events) | {n})
    while i < n:
        for j in [j for j in pos if last[j] < i]:
            sell_all(last[j], j, px_close[last[j], j])
            ends += 1
        if i in events:
            row = sig.row[i - 1]
            if events[i]:
                rebalance(i, sig.score[row])
            else:
                for j in [j for j in pos if sig.leave[row, j]]:
                    sell_all(i, j, exit_price(i, j))
        # nothing trades until the next event or the next price series to end
        stop = min([next(s for s in stops if s > i)] + [last[j] + 1 for j in pos if last[j] >= i])
        idx = list(pos)
        stock[i:stop] = px_ff[i:stop, idx] @ np.array([pos[j] for j in idx]) if idx else 0.0
        equity[i:stop] = cash + stock[i:stop]
        i = stop
    years = n / 252
    return Result(np.diff(equity) / equity[:-1], traded / 2 / equity.mean() / years,
                  float((stock / equity).mean()), paid / equity.mean() / years, ends)


def schedules(dates: pd.DatetimeIndex) -> Dict[str, List[List[int]]]:
    """freq -> list of phases, each a list of decision sessions. Every phase
    also decides on the first session, so all books start invested. The first
    monthly phase is the schedule of garp_rank_backtest.py."""
    pos = pd.Series(np.arange(len(dates)), index=dates)
    month_end = pos.groupby([dates.year, dates.month]).last().to_numpy()
    week_end = pos.groupby(dates.to_period("W")).last().to_numpy()
    n = len(dates)

    def clean(x) -> List[int]:
        return sorted({0} | {int(i) for i in x if i < n})
    return {"2W": [clean(week_end[p::2]) for p in range(2)],
            "M": [clean(month_end + k) for k in DAY_OFFSETS],
            "Q": [clean(month_end[p::3]) for p in range(3)],
            "H": [clean(month_end[p::6]) for p in range(6)]}


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def ols_alpha(y: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Daily alpha, its plain standard error and beta, for every column of y."""
    n = len(x)
    xc = x - x.mean()
    sxx = xc @ xc
    ym = y.mean(0)
    beta = xc @ y / sxx
    alpha = ym - beta * x.mean()
    syy = (y ** 2).sum(0) - n * ym ** 2
    var = np.maximum(syy - beta ** 2 * sxx, 0) / (n - 2)
    return alpha, np.sqrt(var * (1 / n + x.mean() ** 2 / sxx)), beta


def nw_alpha(y: np.ndarray, x: np.ndarray, lags: int = 10) -> Dict[str, float]:
    """Annual alpha with Newey-West t, one series on one or more factors."""
    design = np.column_stack([np.ones(len(y)), x])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    scores = design * resid[:, None]
    meat = scores.T @ scores
    for k in range(1, lags + 1):
        g = scores[k:].T @ scores[:-k]
        meat += (1 - k / (lags + 1)) * (g + g.T)
    bread = np.linalg.inv(design.T @ design)
    se = np.sqrt((bread @ meat @ bread)[0, 0])
    return {"alpha": coef[0] * 252, "alpha_t": coef[0] / se, "alpha_se": se * 252, "beta": coef[1],
            "resid_vol": resid.std() * np.sqrt(252)}


def block_indices(n: int, block: float, rng: np.random.Generator) -> np.ndarray:
    """Stationary bootstrap (Politis & Romano 1994): circular geometric blocks."""
    new = rng.random(n) < 1 / block
    new[0] = True
    begin = np.flatnonzero(new)
    start = rng.integers(0, n, len(begin))
    which = np.cumsum(new) - 1
    return (start[which] + np.arange(n) - begin[which]) % n


def max_t_test(y: np.ndarray, x: np.ndarray, draws: int = 5000, block: float = 21,
               seed: int = 0) -> Dict[str, Any]:
    """One-sided test that ANY column has positive alpha, allowing for the
    number of columns and their correlation (White 2000, Romano & Wolf 2005).

    The same resampled days are used for all columns; each draw keeps the
    largest t-statistic of alpha minus its sample value."""
    alpha, se, _ = ols_alpha(y, x)
    t = alpha / se
    rng = np.random.default_rng(seed)
    top, single = np.empty(draws), np.zeros(len(t))
    for b in range(draws):
        idx = block_indices(len(x), block, rng)
        a, s, _ = ols_alpha(y[idx], x[idx])
        tb = (a - alpha) / s
        top[b] = tb.max()
        single += tb >= t
    adjusted = (1 + (top[:, None] >= t).sum(0)) / (draws + 1)
    return {"t": t, "p_single": (1 + single) / (draws + 1), "p_adjusted": adjusted,
            "t_needed": float(np.quantile(top, 0.95))}


def describe(r: pd.Series, bench: pd.Series, factors: pd.DataFrame) -> Dict[str, float]:
    """Return, risk, SPY alpha and six-factor alpha of a daily return series."""
    rf = factors["RF"].reindex(r.index)
    over, market = r - rf, bench.reindex(r.index) - rf
    curve = np.concatenate([[1.0], (1 + r).cumprod()])
    is_market = np.allclose(over, market)     # no alpha to estimate against itself
    capm = {"beta": 1.0} if is_market else nw_alpha(over.to_numpy(), market.to_numpy())
    out = {"cagr": curve[-1] ** (252 / len(r)) - 1, "vol": r.std() * np.sqrt(252),
           "sharpe": over.mean() / over.std() * np.sqrt(252),
           "max_dd": (curve / np.maximum.accumulate(curve) - 1).min(), **capm}
    six = factors.drop(columns="RF").reindex(r.index).dropna()
    if len(six) > 120 and not is_market:
        ff = nw_alpha(over[six.index].to_numpy(), six.to_numpy())
        out.update({"ff6_alpha": ff["alpha"], "ff6_t": ff["alpha_t"]})
    return {k: float(v) for k, v in out.items()}


def walk_forward(books: pd.DataFrame, bench: pd.Series, rf: pd.Series, by: str) -> Tuple[pd.Series, Dict[int, str]]:
    """Each January pick the best column on all earlier days; hold it a year."""
    over, market = books.sub(rf, axis=0), bench - rf
    parts, picks, prev = [], {}, None
    for year in range(FIRST_OOS_YEAR, books.index[-1].year + 1):
        past = books.index.year < year
        if by == "alpha_t":
            a, s, _ = ols_alpha(over[past].to_numpy(), market[past].to_numpy())
            rating = a / s
        else:
            rating = (over[past].mean() / over[past].std()).to_numpy()
        pick = books.columns[int(np.argmax(rating))]
        chunk = books.loc[books.index.year == year, pick].copy()
        if prev is not None and pick != prev:
            chunk.iloc[0] -= SWITCH_COST
        parts.append(chunk)
        picks[year] = prev = pick
    return pd.concat(parts), picks


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

_S: Dict[str, Any] = {}


def _setup(cache_dir: str, end: str, capital: float) -> None:
    data = load_inputs(cache_dir, end)
    dates = data["close"].index
    pos = pd.Series(np.arange(len(dates)), index=dates)
    _S.update(data=data, capital=capital, plan=schedules(dates), signals={},
              weeks=[int(i) for i in pos.groupby(dates.to_period("W")).last()],
              arrays=(data["open"].to_numpy(), data["close"].to_numpy(), data["close"].ffill().to_numpy()),
              costs={HEADLINE: Costs.tiered(data["dollar"], data["sigma"]),
                     **{f"{c:g}": Costs(flat_bps=c) for c in FLAT_COSTS}})


def _signal(value: str, growth: str) -> Signal:
    key = (value, growth)
    if key not in _S["signals"]:
        data, dates = _S["data"], _S["data"]["close"].index
        days = sorted({i for phases in _S["plan"].values() for p in phases for i in p} | set(_S["weeks"]))
        when = [dates[i] for i in days]
        frames = garp.build_signal_frames(
            when, data["member"].reindex(when).fillna(False).astype(bool), data["raw"], data["fund"],
            data["splits"], data["sic"], "eps_growth" if growth == "eps" else "rev_growth", 5, True, value)
        _S["signals"] = {key: Signal.from_frames(frames, dates, list(data["close"].columns))}
    return _S["signals"][key]


def _book(cfg: Config, phase: int, cost: str, rng=None) -> Result:
    rebal = _S["plan"][cfg.freq][phase]
    checks = [i for i in _S["weeks"] if i not in set(rebal)] if cfg.exits == "weekly" else []
    return simulate(*_S["arrays"], _signal(cfg.value, cfg.growth), rebal, checks, cfg.top_n,
                    _S["costs"][cost], _S["capital"], rng)


def _grid_job(job: Tuple[str, str]) -> List[Dict[str, Any]]:
    """All sizes, frequencies, exits, phases and costs of one signal."""
    return [{"config": c, "phase": p, "cost": k, "res": _book(c, p, k)}
            for c in GRID if (c.value, c.growth) == job
            for k in _S["costs"] for p in range(len(_S["plan"][c.freq]))]


def _random_job(job: Tuple[int, int]) -> Tuple[int, np.ndarray]:
    top_n, seed = job
    cfg = Config(*BASE)._replace(top_n=top_n)
    rng = np.random.default_rng([seed, top_n])
    phase = seed % len(_S["plan"][cfg.freq])
    return top_n, _book(cfg, phase, HEADLINE, rng).returns


def analyse(runs: List[Dict[str, Any]], randoms: List[Tuple[int, np.ndarray]], spy: pd.Series,
            factors: pd.DataFrame) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """All tables of the study. Returns (report, per-configuration table, books)."""
    bench = spy.pct_change().iloc[1:]
    days = bench.index
    rf = factors["RF"].reindex(days)
    market = (bench - rf).to_numpy()
    halves = {"full": days >= days[0], "first": days < SPLIT, "second": days >= SPLIT}

    def books(cost: str, phase: Optional[int] = None) -> pd.DataFrame:
        parts: Dict[str, List[np.ndarray]] = {}
        for r in runs:
            if r["cost"] == cost and phase in (None, r["phase"]):
                parts.setdefault(r["config"].label, []).append(r["res"].returns)
        return pd.DataFrame({k: np.mean(v, axis=0) for k, v in parts.items()}, index=days)

    main = books(HEADLINE)
    over = main.sub(rf, axis=0).to_numpy()
    report: Dict[str, Any] = {"start": str(days[0].date()), "end": str(days[-1].date()),
                              "factors_end": str(factors.dropna().index[-1].date()),
                              "SPY": {h: describe(bench[m], bench, factors) for h, m in halves.items()}}

    # -- grid table
    rows = []
    for c in GRID:
        own = [r for r in runs if r["config"] == c and r["cost"] == HEADLINE]
        row = {"config": c.label, **c._asdict(), **describe(main[c.label], bench, factors)}
        for name in ("first", "second"):
            part = describe(main.loc[halves[name], c.label], bench, factors)
            row.update({f"{name}_alpha": part["alpha"], f"{name}_t": part["alpha_t"]})
        for k in ("turnover", "invested", "cost", "data_ends"):
            row[k] = float(np.mean([getattr(r["res"], k) for r in own]))
        rows.append(row)
    table = pd.DataFrame(rows).set_index("config")

    # -- any alpha at all, allowing for the number of tries
    six = factors.drop(columns="RF").reindex(days).dropna()
    keep = days.isin(six.index)
    # remove the five non-market factor exposures, then test alpha to the market
    design = six.to_numpy()
    loads = np.linalg.lstsq(np.column_stack([np.ones(len(six)), design]), over[keep], rcond=None)[0]
    tests = {name: (frame.sub(rf, axis=0).to_numpy(), market) for name, frame in {
        "average_book": main, "original_schedule": books(HEADLINE, 0),
        "average_book_no_cost": books("0"), "average_book_5bps": books("5")}.items()}
    tests["six_factor"] = (over[keep] - design[:, 1:] @ loads[2:], design[:, 0])
    report["family"] = {}
    with ProcessPoolExecutor() as pool:
        done = dict(zip(tests, pool.map(max_t_test, *zip(*tests.values()))))
    for name, test in done.items():
        best = int(np.argmax(test["t"]))
        report["family"][name] = {
            "configs": len(test["t"]), "best": main.columns[best], "best_t": float(test["t"][best]),
            "best_alpha": float(ols_alpha(*tests[name])[0][best] * 252),
            "best_p_single": float(test["p_single"][best]),
            "best_p_adjusted": float(test["p_adjusted"][best]), "t_needed": test["t_needed"],
            "n_p_single_below_5pct": int((test["p_single"] < 0.05).sum()),
            "n_alpha_positive": int((test["t"] > 0).sum())}
    table["p_single"] = done["average_book"]["p_single"]
    table["p_adjusted"] = done["average_book"]["p_adjusted"]

    # -- split halves
    half_t = {h: pd.Series(np.divide(*ols_alpha(over[halves[h]], market[halves[h]])[:2]), index=main.columns)
              for h in ("first", "second")}
    report["split"] = {"rank_correlation": float(half_t["first"].rank().corr(half_t["second"].rank()))}
    for a, b in (("first", "second"), ("second", "first")):
        pick = half_t[a].idxmax()
        report["split"][f"pick_{a}"] = {
            "config": pick, "in_sample": describe(main.loc[halves[a], pick], bench, factors),
            "other_half": describe(main.loc[halves[b], pick], bench, factors),
            "other_half_rank": int((half_t[b] > half_t[b][pick]).sum() + 1)}

    # -- walk-forward
    report["walk_forward"] = {}
    unseen = days.year >= FIRST_OOS_YEAR
    for by in ("alpha_t", "sharpe"):
        chain, picks = walk_forward(main, bench, rf, by)
        report["walk_forward"][by] = {**describe(chain, bench, factors), "picks": picks,
                                      "by_year": {int(y): float((1 + g).prod() - 1)
                                                  for y, g in chain.groupby(chain.index.year)}}
    base = Config(*BASE).label
    report["walk_forward"]["starting_config"] = describe(main.loc[unseen, base], bench, factors)
    report["walk_forward"]["average_of_grid"] = describe(main.loc[unseen].mean(axis=1), bench, factors)
    report["walk_forward"]["SPY"] = {**describe(bench[unseen], bench, factors), "by_year": {
        int(y): float((1 + g).prod() - 1) for y, g in bench[unseen].groupby(bench[unseen].index.year)}}

    # -- the starting configuration
    report["base"] = {
        "original_5bps_month_end": describe(books("5", 0)[base], bench, factors),
        "by_phase": {DAY_OFFSETS[p]: describe(books(HEADLINE, p)[base], bench, factors)
                     for p in range(len(DAY_OFFSETS))},
        "halves": {h: describe(main.loc[m, base], bench, factors) for h, m in halves.items()},
        "by_cost": {k: describe(books(k)[base], bench, factors) for k in _S["costs"]}}
    report["sizes_by_cost"] = {
        n: {k: describe(books(k)[Config(*BASE)._replace(top_n=n).label], bench, factors) for k in _S["costs"]}
        for n in SIZES}
    b = report["base"]["halves"]["full"]
    years = len(days) / 252
    report["power"] = {"years": years, "smallest_alpha_detectable_t2": 2 * b["alpha_se"],
                       "years_needed_for_t2_at_this_alpha":
                           years * (2 / b["alpha_t"]) ** 2 if b["alpha_t"] > 0 else None}

    # -- random picks from the same basket; both sides judged one book at a time
    report["random"] = {}
    for n in SIZES:
        label = Config(*BASE)._replace(top_n=n).label
        null = np.column_stack([r for k, r in randoms if k == n]) - rf.to_numpy()[:, None]
        own = np.column_stack([books(HEADLINE, p)[label] for p in range(len(DAY_OFFSETS))]) - rf.to_numpy()[:, None]
        row = {}
        for h, m in halves.items():
            na, oa = ols_alpha(null[m], market[m])[0] * 252, ols_alpha(own[m], market[m])[0] * 252
            row[h] = {"alpha": float(oa.mean()), "random_median": float(np.median(na)),
                      "percentile": float((na < oa.mean()).mean() * 100)}
        report["random"][n] = row
    return report, table, main


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command line entry point."""
    ap = argparse.ArgumentParser(description="GARP robustness study")
    ap.add_argument("--cache-dir", default=garp.CACHE_DIR, help="caches of garp_rank_backtest.py")
    ap.add_argument("--end", default="2026-12-04", help="last day of the cached data")
    ap.add_argument("--factors-dir", required=True,
                    help="folder with Ken French's daily 5-factor and momentum CSVs, unzipped")
    ap.add_argument("--capital", type=float, default=100_000.0, help="account size for market impact")
    ap.add_argument("--random-runs", type=int, default=200, help="per portfolio size")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    setup = (a.cache_dir, a.end, a.capital)
    _setup(*setup)
    with ProcessPoolExecutor(a.workers, initializer=_setup, initargs=setup) as pool:
        runs = [r for part in pool.map(_grid_job, list(product(VALUES, GROWTHS))) for r in part]
        logger.info("Grid: %d books in %.0fs", len(runs), time.time() - t0)
        randoms = list(pool.map(_random_job, [(n, s) for n in SIZES for s in range(a.random_runs)], chunksize=10))
    spy = _S["data"]["spy"]
    factors = load_factors(a.factors_dir, spy.index)
    report, table, books = analyse(runs, randoms, spy, factors)
    report["settings"] = {k: v for k, v in vars(a).items() if k not in ("cache_dir", "factors_dir", "out")}
    with open(os.path.join(a.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    table.to_csv(os.path.join(a.out, "grid.csv"), float_format="%.5g")
    books.assign(SPY=spy.pct_change()).to_csv(os.path.join(a.out, "daily_returns.csv"), float_format="%.6g")
    logger.info("Done in %.0fs. Outputs in %s", time.time() - t0, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
