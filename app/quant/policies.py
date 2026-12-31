"""Policies: turn signals into target weights.

Target tables are (date x symbol) with these semantics, shared with
``simulator.simulate``: NaN = leave the holding alone, 0 = sell it all,
w > 0 = hold ``w`` of equity. Row ``d`` is decided at the close of ``d``.
"""
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from quant.signals import daily_returns, realized_vol, sma


# ---------------------------------------------------------------------------
# Single-date rules (used live and, row by row, in research)
# ---------------------------------------------------------------------------

def rank_buffer_selection(scores: pd.Series, held: Sequence[str], slots: int,
                          buffer: int) -> List[str]:
    """Names to hold: keep holdings ranked within ``buffer``, then fill by rank.

    ``scores`` must already be restricted to eligible names. The buffer cuts
    turnover: a holding is replaced only once it is clearly out of favour.
    """
    ranked = scores.dropna().sort_values(ascending=False, kind="stable")
    keep_zone = set(ranked.index[:buffer])
    keep = [s for s in ranked.index if s in set(held) and s in keep_zone][:slots]
    chosen = set(keep)
    fill = [s for s in ranked.index if s not in chosen][:slots - len(keep)]
    return keep + fill


def inverse_vol_weights(vol: pd.Series, max_weight: float = 1.0) -> pd.Series:
    """Weights proportional to 1/vol, summing to at most 1, each capped."""
    inv = 1.0 / vol.where(vol > 0)
    total = inv.sum()
    if not np.isfinite(total) or total <= 0:
        return pd.Series(0.0, index=vol.index)
    return (inv / total).fillna(0.0).clip(upper=max_weight)


def min_variance_weights(returns: pd.DataFrame, steps: int = 500) -> pd.Series:
    """Long-only minimum-variance weights summing to 1 (exponentiated gradient)."""
    cov = np.nan_to_num(returns.cov().to_numpy())
    scale = float(np.trace(cov)) / max(len(cov), 1)
    weights = np.full(len(cov), 1.0 / len(cov))
    if scale <= 0:
        return pd.Series(weights, index=returns.columns)
    for _ in range(steps):
        weights = weights * np.exp(-0.5 * (cov @ weights) / scale)
        weights /= weights.sum()
    return pd.Series(weights, index=returns.columns)


def trend_weights(close: pd.DataFrame, sma_days: int = 200, vol_days: int = 63,
                  max_weight: float = 0.25, vol_target: Optional[float] = None) -> pd.Series:
    """Asset-class trend following at the last row of ``close``.

    Every asset gets an inverse-volatility share of capital; the share is held
    only while the asset closes above its long moving average, else it stays
    in cash (Faber 2007; Moskowitz, Ooi and Pedersen 2012). With ``vol_target``
    the book is scaled down (never up) to that annualized volatility, using
    the covariance of the last ``vol_days`` returns.
    """
    window = close.iloc[-(max(sma_days, vol_days) + 1):]
    last = window.iloc[-1]
    vol = realized_vol(window, vol_days).iloc[-1]
    average = sma(window, sma_days).iloc[-1]
    usable = last.notna() & average.notna() & (vol > 0)
    weights = inverse_vol_weights(vol.where(usable), max_weight)
    weights = weights.where(last > average, 0.0)
    if vol_target and weights.sum() > 0:
        cov = daily_returns(window).iloc[-vol_days:][weights.index].cov().fillna(0.0) * 252
        book_vol = float(np.sqrt(max(weights @ cov @ weights, 0.0)))
        if book_vol > vol_target:
            weights = weights * (vol_target / book_vol)
    return weights


def dual_momentum_weights(close: pd.DataFrame, top: int = 3,
                          lookbacks: Sequence[int] = (63, 126, 252)) -> pd.Series:
    """Dual momentum at the last row of ``close`` (Antonacci 2014).

    Relative: the ``top`` assets by their average 3, 6 and 12 month return,
    1/top each. Absolute: only assets whose average return is positive
    qualify, so in a broad decline slots stay empty.
    """
    last = close.iloc[-1]
    speed = pd.concat([last / close.iloc[-1 - days] - 1.0 for days in lookbacks],
                      axis=1).mean(axis=1, skipna=False)
    chosen = speed[speed > 0].nlargest(top).index
    return pd.Series(1.0 / top, index=chosen).reindex(close.columns, fill_value=0.0)


def rotation_weights(close: pd.DataFrame, trend_assets: Sequence[str],
                     momentum_assets: Sequence[str]) -> pd.Series:
    """Half asset-class trend following, half dual momentum.

    The two rules fail at different times and neither is clearly better, so
    the split avoids having to pick one from the same history.
    """
    trend = trend_weights(close[list(trend_assets)])
    fast = dual_momentum_weights(close[list(momentum_assets)])
    return (0.5 * trend).add(0.5 * fast, fill_value=0.0)


def park_cash(weights: pd.Series, cash_asset: str) -> pd.Series:
    """Put the uninvested remainder in ``cash_asset`` (a T-bill fund)."""
    out = weights.copy()
    out[cash_asset] = out.get(cash_asset, 0.0) + max(0.0, 1.0 - float(weights.sum()))
    return out


# ---------------------------------------------------------------------------
# Whole-history target tables (research)
# ---------------------------------------------------------------------------

def rebalance_days(index: pd.DatetimeIndex, freq: str, offset: int = 0) -> np.ndarray:
    """Row numbers of decision days: ``offset`` sessions before each period end.

    ``freq`` is ``"W"`` (week) or ``"M"`` (month). Varying ``offset`` measures
    how much a result depends on the arbitrary choice of day.
    """
    period = index.to_period("W-SUN" if freq == "W" else "M")
    last = np.flatnonzero(np.append(period[1:] != period[:-1], False))
    days = last - offset
    return days[days >= 0]


@dataclass(frozen=True)
class RankRule:
    """Hold the top ``slots`` names by score, with a rank buffer."""

    slots: int = 20
    buffer: int = 40
    exposure: Optional[pd.Series] = None  # date -> share of equity invested
    resize: bool = False                  # reset weights at every rebalance


def rank_targets(score: pd.DataFrame, eligible: pd.DataFrame, days: Iterable[int],
                 rule: RankRule, start: int = 0) -> pd.DataFrame:
    """Target table for a ranked basket. ``eligible`` gates both entry and holding."""
    out = np.full(score.shape, np.nan, dtype=np.float32)
    masked = score.where(eligible)
    column = {s: j for j, s in enumerate(score.columns)}
    held: List[str] = []
    last_level = 1.0
    for i in days:
        if i < start:
            continue
        level = 1.0 if rule.exposure is None else float(rule.exposure.iloc[i])
        chosen = rank_buffer_selection(masked.iloc[i], held, rule.slots, rule.buffer) if level > 0 else []
        weight = level / rule.slots
        for s in held:
            if s not in chosen:
                out[i, column[s]] = 0.0
        for s in chosen:
            if s not in held or rule.resize or level != last_level:
                out[i, column[s]] = weight
        held, last_level = chosen, level
    return pd.DataFrame(out, index=score.index, columns=score.columns)


def slot_targets(entry_score: pd.DataFrame, exit_signal: pd.DataFrame, slots: int,
                 max_hold: int, start: int = 0) -> pd.DataFrame:
    """Daily entries (best finite score first) into free slots; exit on signal or age."""
    out = np.full(entry_score.shape, np.nan, dtype=np.float32)
    score = entry_score.to_numpy(dtype=float)
    leave = exit_signal.to_numpy(dtype=bool)
    age: Dict[int, int] = {}
    for i in range(start, len(score)):
        for j in list(age):
            age[j] += 1
            if leave[i, j] or age[j] >= max_hold:
                out[i, j] = 0.0
                del age[j]
        free = slots - len(age)
        if free <= 0:
            continue
        candidates = np.flatnonzero(np.isfinite(score[i]))
        for j in candidates[np.argsort(-score[i, candidates], kind="stable")]:
            if free == 0:
                break
            if j in age or out[i, j] == 0.0:
                continue
            out[i, j] = 1.0 / slots
            age[int(j)] = 0
            free -= 1
    return pd.DataFrame(out, index=entry_score.index, columns=entry_score.columns)


def weight_targets(close: pd.DataFrame, days: Iterable[int],
                   rule: Callable[[pd.DataFrame], pd.Series], history: int = 253,
                   start: int = 0) -> pd.DataFrame:
    """Target table that applies ``rule`` to the last ``history`` rows on each decision day.

    An asset the rule does not name is sold: its target is 0, not "leave alone".
    """
    out = np.full(close.shape, np.nan, dtype=np.float32)
    for i in days:
        if i >= max(start, history - 1):
            out[i] = rule(close.iloc[i - history + 1:i + 1]).reindex(close.columns).fillna(0.0).to_numpy()
    return pd.DataFrame(out, index=close.index, columns=close.columns)


def turn_of_month(index: pd.DatetimeIndex, before: int = 1, after: int = 3) -> pd.Series:
    """True at the closes whose NEXT session is a month's last ``before`` or first ``after``.

    The month's length comes from the business-day calendar, which is known in
    advance; an exchange holiday can move the window by a day.
    """
    following = index[1:].append(index[-1:] + pd.offsets.BDay(1))
    first = [np.busday_count(d.replace(day=1).date(), d.date()) < after for d in following]
    left = [np.busday_count(d.date(), (d + pd.offsets.MonthBegin(1)).date()) <= before
            for d in following]
    return pd.Series(np.array(first) | np.array(left), index=index)


def hold_after(signal: pd.Series, days: int) -> pd.Series:
    """True on a signal day and the ``days - 1`` sessions after it."""
    return signal.astype(float).rolling(days, min_periods=1).max() > 0
