"""A wide set of published daily strategies for the strategy lab.

Declared before any of them was run. Each uses the parameters of its source or
the common textbook ones; none was tuned. Every entry is a trial in the lab's
overfitting statistics, including the ones that lose.

Not covered, because the data or the accounts do not allow it: short selling
(pairs, long-short factors), options, earnings surprises, value and quality
(point-in-time fundamentals), and intraday rules.
"""
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from quant import policies, signals

CASH = "BIL"
Panel = Dict[str, pd.DataFrame]
Variants = Dict[str, Dict[str, Any]]
Rule = Callable[[pd.DataFrame], pd.Series]


def shuffled(score: pd.DataFrame, seed: Optional[int]) -> pd.DataFrame:
    """Give each stock another stock's score history (None = leave as is)."""
    if seed is None:
        return score
    order = np.random.default_rng(seed).permutation(score.shape[1])
    return pd.DataFrame(score.to_numpy()[:, order], index=score.index, columns=score.columns)


# ---------------------------------------------------------------------------
# Stocks
# ---------------------------------------------------------------------------

def stock_scores(panel: Panel) -> Dict[str, pd.DataFrame]:
    """Cross-sectional scores; higher is better."""
    close = panel["close"]
    market = close["SPY"]
    volatility = signals.realized_vol(close, 252)
    steady = signals.momentum(close).rank(axis=1, pct=True) + (-volatility).rank(axis=1, pct=True)
    return {
        "mom6_1": signals.momentum(close, 126, 21),                       # Jegadeesh, Titman 1993
        "high52": signals.nearness_to_high(close),                        # George, Hwang 2004
        "residual_mom": signals.residual_momentum(close, market),         # Blitz et al. 2011
        "smooth_mom": signals.trend_quality(close),                       # Clenow 2015
        "low_beta": -signals.rolling_beta(close, market),                 # Frazzini, Pedersen 2014
        "low_max": -signals.max_daily_return(close),                      # Bali et al. 2011
        "reversal_1m": -signals.momentum(close, 21, 0),                   # Jegadeesh 1990
        "reversal_1w": -signals.momentum(close, 5, 0),                    # Lehmann 1990
        "ma_ratio": signals.sma(close, 21) / signals.sma(close, 200),     # Avramov et al. 2021
        "same_month": close.shift(231) / close.shift(252) - 1.0,          # Heston, Sadka 2008
        "overnight_mom": signals.overnight_momentum(panel["open"], close),  # Lou et al. 2019
        "mom_and_lowvol": steady,                                         # Blitz, van Vliet 2018
    }


def stock_library(panel: Panel, start: int) -> Variants:
    """Stock rules on the point-in-time universe."""
    close = panel["close"]
    index = close.index
    alive = panel["member"] & close.notna()
    scores = stock_scores(panel)
    top20, top50 = policies.RankRule(20, 40), policies.RankRule(50, 100)
    out: Variants = {}

    def ranked(name: str, score: str, freq: str, rule: policies.RankRule) -> None:
        def build(offset: int, seed: Optional[int]) -> pd.DataFrame:
            return policies.rank_targets(shuffled(scores[score], seed), alive,
                                         policies.rebalance_days(index, freq, offset), rule, start)
        out[name] = {"build": build, "offsets": range(5) if freq == "W" else range(0, 20, 4),
                     "band": 0.1, "null": True}

    for score in scores:
        weekly = score == "reversal_1w"
        ranked(f"{score}_top20_{'W' if weekly else 'M'}", score, "W" if weekly else "M", top20)
    for score in ("high52", "residual_mom", "mom_and_lowvol"):
        ranked(f"{score}_top50_M", score, "M", top50)

    # Volatility-managed momentum (Barroso and Santa-Clara 2015): exposure is
    # 15% over the recent volatility of an equal-weight momentum basket.
    winners = signals.momentum(close).where(alive).rank(axis=1, pct=True) > 0.9
    basket = signals.daily_returns(close).where(winners.shift(1, fill_value=False)).mean(axis=1)
    scaled = (0.15 / (basket.rolling(126, min_periods=60).std() * np.sqrt(252))).clip(upper=1.0).fillna(1.0)
    scores["mom12_1"] = signals.momentum(close)
    ranked("mom12_1_top20_M_volmanaged", "mom12_1", "M",
           policies.RankRule(20, 40, exposure=scaled.round(1)))

    def slots(entry: pd.DataFrame, leave: pd.DataFrame, count: int, max_hold: int):
        def build(_offset: int, seed: Optional[int]) -> pd.DataFrame:
            exits = shuffled(leave.astype(float), seed) > 0
            return policies.slot_targets(shuffled(entry, seed).where(alive), exits, count, max_hold, start)
        return {"build": build, "offsets": [0], "band": 0, "null": True}

    speed = signals.momentum(close, 126, 0)
    high55 = close.shift(1).rolling(55, min_periods=55).max()
    low20 = close.shift(1).rolling(20, min_periods=20).min()
    out["breakout_55_20"] = slots(speed.where(close > high55), close < low20, 20, 10_000)  # Turtle rules
    mean, spread = signals.sma(close, 20), close.rolling(20, min_periods=20).std()
    stretch = (mean - close) / spread.where(spread > 0)
    out["bollinger_dip_20"] = slots(stretch.where((stretch > 2) & (close > signals.sma(close, 200))),
                                 close > mean, 20, 20)
    return out


# ---------------------------------------------------------------------------
# ETFs: single-date rules (last row of ``close`` -> weights)
# ---------------------------------------------------------------------------

def fixed_mix(mix: Dict[str, float]) -> Rule:
    """Constant weights, reset at every rebalance."""
    return lambda _close: pd.Series(mix)


def risk_parity(close: pd.DataFrame) -> pd.Series:
    """Inverse-volatility weights, always invested."""
    return policies.inverse_vol_weights(signals.realized_vol(close, 63).iloc[-1])


def momentum_13612(close: pd.DataFrame) -> pd.Series:
    """Keller's fast score: weighted 1, 3, 6 and 12 month returns."""
    last = close.iloc[-1]
    return sum(k * (last / close.iloc[-1 - days] - 1.0) / 4.0
               for k, days in ((12, 21), (4, 63), (2, 126), (1, 252)))


def vigilant(offense: Sequence[str], defense: Sequence[str]) -> Rule:
    """Vigilant asset allocation (Keller, Keuning 2017): any weak asset means defense."""
    def rule(close: pd.DataFrame) -> pd.Series:
        score = momentum_13612(close)
        pool = offense if (score[list(offense)] > 0).all() else defense
        return pd.Series({score[list(pool)].idxmax(): 1.0})
    return rule


def protective(assets: Sequence[str], safe: str, top: int = 6) -> Rule:
    """Protective asset allocation (Keller, Keuning 2016): bonds grow as breadth falls."""
    def rule(close: pd.DataFrame) -> pd.Series:
        score = (close[list(assets)].iloc[-1] / close[list(assets)].iloc[-252:].mean() - 1.0)
        good = score[score > 0]
        bonds = min(1.0, (len(assets) - len(good)) / (len(assets) / 2.0))
        weights = pd.Series((1.0 - bonds) / top, index=good.nlargest(top).index)
        weights[safe] = weights.get(safe, 0.0) + bonds
        return weights
    return rule


def adaptive(close: pd.DataFrame, top: int = 5) -> pd.Series:
    """Adaptive asset allocation (Butler et al. 2012): 6-month winners, minimum variance."""
    speed = close.iloc[-1] / close.iloc[-127] - 1.0
    chosen = list(speed.nlargest(top).index)
    return policies.min_variance_weights(signals.daily_returns(close[chosen]).iloc[-63:])


def global_equities(close: pd.DataFrame) -> pd.Series:
    """Global equities momentum (Antonacci 2014): SPY or EFA, else bonds."""
    year = close.iloc[-1] / close.iloc[-253] - 1.0
    if year["SPY"] <= 0:
        return pd.Series({"IEF": 1.0})
    return pd.Series({"SPY" if year["SPY"] >= year["EFA"] else "EFA": 1.0})


def absolute_momentum(asset: str) -> Rule:
    """Hold ``asset`` while its 12-month return is positive."""
    return lambda close: pd.Series(
        {asset: float(close[asset].iloc[-1] > close[asset].iloc[-253])})


def credit_signal(close: pd.DataFrame) -> pd.Series:
    """Stocks while high-yield bonds beat Treasuries over 3 months."""
    gain = close.iloc[-1] / close.iloc[-64] - 1.0
    return pd.Series({"SPY": float(gain["HYG"] > gain["IEF"])})


def vol_target(asset: str, target: float) -> Rule:
    """Moreira and Muir (2017), without leverage."""
    def rule(close: pd.DataFrame) -> pd.Series:
        vol = float(signals.realized_vol(close[[asset]], 21).iloc[-1, 0])
        return pd.Series({asset: min(1.0, target / vol) if vol > 0 else 0.0})
    return rule


def low_vol_sectors(close: pd.DataFrame, top: int = 3) -> pd.Series:
    """The calmest sectors, equally weighted."""
    calm = signals.realized_vol(close, 252).iloc[-1].nsmallest(top).index
    return pd.Series(1.0 / top, index=calm)


# ---------------------------------------------------------------------------
# ETFs: variants
# ---------------------------------------------------------------------------

def etf_library(panel: Panel, start: int, asset_classes: List[str], sectors: List[str]) -> Variants:
    """Allocation, timing and calendar rules on liquid ETFs."""
    close = panel["close"]
    index = close.index
    out: Variants = {}

    def periodic(name: str, assets: Sequence[str], rule: Rule, freq: str = "M") -> None:
        assets = list(assets)
        if not set(assets) <= set(close.columns):
            return

        def build(offset: int, _seed: Optional[int]) -> pd.DataFrame:
            source = close[assets].assign(**{CASH: np.nan})
            return policies.weight_targets(
                source, policies.rebalance_days(index, freq, offset),
                lambda c: policies.park_cash(rule(c[assets]), CASH), start=start,
            ).reindex(columns=close.columns)
        out[name] = {"build": build, "offsets": range(5) if freq == "W" else range(0, 20, 4), "band": 0.1}

    periodic("stocks60_bonds40", ["SPY", "IEF"], fixed_mix({"SPY": 0.6, "IEF": 0.4}))
    periodic("permanent_portfolio", ["SPY", "TLT", "GLD"],
             fixed_mix({"SPY": 0.25, "TLT": 0.25, "GLD": 0.25}))
    periodic("equal_weight_assets", asset_classes, fixed_mix({a: 1 / len(asset_classes) for a in asset_classes}))
    periodic("risk_parity", ["SPY", "TLT", "IEF", "GLD", "DBC"], risk_parity)
    periodic("vigilant_g4", ["SPY", "EFA", "EEM", "LQD", "IEF", "TLT"],
             vigilant(["SPY", "EFA", "EEM", "IEF"], ["LQD", "IEF", "TLT"]))
    periodic("protective", asset_classes, protective([a for a in asset_classes if a != "IEF"], "IEF"))
    periodic("adaptive_top5", asset_classes, adaptive)
    periodic("global_equities", ["SPY", "EFA", "IEF"], global_equities)
    periodic("spy_abs_momentum", ["SPY"], absolute_momentum("SPY"))
    periodic("qqq_abs_momentum", ["QQQ"], absolute_momentum("QQQ"))
    periodic("credit_signal", ["SPY", "HYG", "IEF"], credit_signal)
    periodic("low_vol_sectors", sectors, low_vol_sectors)
    periodic("factor_etf_momentum", ["MTUM", "QUAL", "USMV", "VLUE"],
             lambda c: policies.dual_momentum_weights(c, top=2))
    periodic("spy_vol_target12_W", ["SPY"], vol_target("SPY", 0.12), "W")
    periodic("qqq_vol_target15_W", ["QQQ"], vol_target("QQQ", 0.15), "W")

    def switched(name: str, asset: str, on: pd.Series) -> None:
        """Hold ``asset`` while ``on`` (known at the close), else T-bills."""
        def build(_offset: int, _seed: Optional[int]) -> pd.DataFrame:
            state = on.astype(float).to_numpy()
            table = pd.DataFrame(np.nan, index=index, columns=close.columns)
            change = np.append(True, state[1:] != state[:-1])
            change[start] = True
            table[asset] = np.where(change, state, np.nan)
            table[CASH] = np.where(change, 1.0 - state, np.nan)
            return table
        out[name] = {"build": build, "offsets": [0], "band": 0}

    spy, qqq = close["SPY"], close["QQQ"]
    switched("spy_golden_cross", "SPY", spy.rolling(50).mean() > spy.rolling(200).mean())
    switched("qqq_200dma", "QQQ", qqq > qqq.rolling(200).mean())
    switched("turn_of_month", "SPY", policies.turn_of_month(index))            # Lakonishok, Smidt 1988
    # Decided one session ahead: the trade happens at the next open.
    ahead = pd.Series(index, index=index).shift(-1).fillna(index[-1] + pd.offsets.BDay(1)).dt.month
    switched("winter_months", "SPY", ahead.isin([11, 12, 1, 2, 3, 4]))         # Bouman, Jacobsen 2002
    drop = (spy.diff() < 0).astype(int).rolling(3).sum() == 3
    switched("spy_three_down_days", "SPY", policies.hold_after(drop & (spy > spy.rolling(200).mean()), 5))
    if "high" in panel and "low" in panel:  # close near the day's low, then near its high
        low = panel["low"]["SPY"]
        reach = panel["high"]["SPY"] - low
        place = ((spy - low) / reach.where(reach > 0)).fillna(0.5)
        state = pd.Series(np.nan, index=index).mask(place < 0.2, 1.0).mask(place > 0.8, 0.0)
        switched("spy_close_near_low", "SPY", state.ffill().fillna(0.0) > 0)   # Pagonidis 2014
    return out
