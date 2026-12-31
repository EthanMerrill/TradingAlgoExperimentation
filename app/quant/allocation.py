"""Allocation rules: split capital between strategies from their past returns.

A rule maps base weights and past daily returns (above cash, date x strategy,
nothing later than the decision close) to target weights. Targets are never
negative and never sum to more than the base weights do; what is left stays in
cash. Pure functions, used by the research lab and the weekly evaluation alike.
"""
from typing import Callable, Dict

import numpy as np
import pandas as pd

AllocationRule = Callable[[pd.Series, pd.DataFrame], pd.Series]

TRADING_DAYS = 252
MIN_DAYS = 60        # a strategy with fewer returns keeps its base weight
SHARPE_PRIOR_DAYS = 504  # days of history at which a measured Sharpe gets half trust


def _scaled(raw: pd.Series, base: pd.Series) -> pd.Series:
    """``raw`` rescaled to the total of ``base``; base itself if raw is unusable."""
    raw = raw.reindex(base.index)
    total = raw.sum()
    if raw.isna().any() or (raw < 0).any() or not np.isfinite(total) or total <= 0:
        return base.copy()
    return raw * (base.sum() / total)


def _enough(returns: pd.DataFrame) -> bool:
    return len(returns) >= MIN_DAYS and bool((returns.notna().sum() >= MIN_DAYS).all())


def fixed(base: pd.Series, _returns: pd.DataFrame) -> pd.Series:
    """The configured weights."""
    return base.copy()


def inverse_vol(days: int = 63) -> AllocationRule:
    """Base weight over recent volatility: calmer strategies get more."""
    def rule(base: pd.Series, returns: pd.DataFrame) -> pd.Series:
        recent = returns.iloc[-days:]
        if not _enough(recent):
            return base.copy()
        vol = recent.std()
        return _scaled(base / vol.where(vol > 1e-9), base)
    return rule


def shrunk_sharpe(returns: pd.DataFrame) -> pd.Series:
    """Annual Sharpe ratios pulled toward their common average.

    A year of returns measures a Sharpe ratio to within about 1.0 either way,
    so a short record says little about which strategy is better.
    """
    count = returns.notna().sum()
    vol = returns.std()
    raw = (returns.mean() / vol.where(vol > 1e-9) * np.sqrt(TRADING_DAYS)).fillna(0.0)
    trust = count / (count + SHARPE_PRIOR_DAYS)
    return raw.mean() + trust * (raw - raw.mean())


def sharpe_tilt(days: int = 252, strength: float = 1.0) -> AllocationRule:
    """Tilt base weights toward strategies with the better recent Sharpe ratio."""
    def rule(base: pd.Series, returns: pd.DataFrame) -> pd.Series:
        recent = returns.iloc[-days:]
        if not _enough(recent):
            return base.copy()
        score = shrunk_sharpe(recent)
        return _scaled(base * np.exp(strength * (score - score.mean())), base)
    return rule


def winners(days: int = 126, share: float = 0.5) -> AllocationRule:
    """Only the best ``share`` of strategies by recent return (performance chasing)."""
    def rule(base: pd.Series, returns: pd.DataFrame) -> pd.Series:
        recent = returns.iloc[-days:]
        if not _enough(recent):
            return base.copy()
        count = max(1, int(round(len(base) * share)))
        best = (1.0 + recent).prod().nlargest(count).index
        return _scaled(base.where(base.index.isin(best), 0.0), base)
    return rule


def equity_trend(days: int = 200) -> AllocationRule:
    """Drop a strategy to cash while its equity curve is under its moving average."""
    def rule(base: pd.Series, returns: pd.DataFrame) -> pd.Series:
        recent = returns.iloc[-days:]
        if not _enough(recent):
            return base.copy()
        curve = (1.0 + recent.fillna(0.0)).cumprod()
        return base.where(curve.iloc[-1] >= curve.mean(), 0.0)
    return rule


def drawdown_cut(days: int = 252, limit: float = 0.10, keep: float = 0.5) -> AllocationRule:
    """Hold back part of a strategy's capital while it is ``limit`` below its high."""
    def rule(base: pd.Series, returns: pd.DataFrame) -> pd.Series:
        curve = (1.0 + returns.iloc[-days:].fillna(0.0)).cumprod()
        if len(curve) < MIN_DAYS:
            return base.copy()
        depth = 1.0 - curve.iloc[-1] / curve.max().clip(lower=1.0)
        return base.where(depth <= limit, base * keep)
    return rule


def vol_target(target: float = 0.10, days: int = 63) -> AllocationRule:
    """Scale the whole book down when its recent volatility exceeds ``target``."""
    def rule(base: pd.Series, returns: pd.DataFrame) -> pd.Series:
        recent = returns.iloc[-days:]
        if not _enough(recent):
            return base.copy()
        vol = float((recent.fillna(0.0) @ base).std() * np.sqrt(TRADING_DAYS))
        return base * (min(1.0, target / vol) if vol > 0 else 1.0)
    return rule


def chain(*rules: AllocationRule) -> AllocationRule:
    """Apply rules one after another, each to the previous one's weights."""
    def rule(base: pd.Series, returns: pd.DataFrame) -> pd.Series:
        for step in rules:
            base = step(base, returns)
        return base
    return rule


# Every rule here is a trial. Declared before any of them was run.
RULES: Dict[str, AllocationRule] = {
    "fixed": fixed,
    "inverse_vol_63": inverse_vol(63),
    "inverse_vol_252": inverse_vol(252),
    "sharpe_tilt_126": sharpe_tilt(126),
    "sharpe_tilt_252": sharpe_tilt(252),
    "sharpe_tilt_252_strong": sharpe_tilt(252, 3.0),
    "winners_63": winners(63),
    "winners_126": winners(126),
    "winners_252": winners(252),
    "equity_trend_200": equity_trend(200),
    "drawdown_cut_10": drawdown_cut(),
    "vol_target_10": vol_target(0.10),
    "inverse_vol_and_tilt": chain(inverse_vol(63), sharpe_tilt(252)),
    "tilt_and_vol_target": chain(sharpe_tilt(252), vol_target(0.10)),
}


def limit_turnover(target: pd.Series, previous: pd.Series, limit: float) -> pd.Series:
    """Move from ``previous`` toward ``target``, shifting at most ``limit`` of capital.

    Capital moved is the larger of what is added and what is taken away.
    """
    change = target - previous.reindex(target.index).fillna(0.0)
    moved = max(float(change.clip(lower=0).sum()), float(-change.clip(upper=0).sum()))
    if moved <= limit:
        return target.copy()
    return target - change * (1.0 - limit / moved)
