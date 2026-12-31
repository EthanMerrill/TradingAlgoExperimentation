"""Position sizing (pure functions).

A position's target notional is the smallest of

* ``equity * size_pct`` -- the equal-weight size,
* ``equity * risk_per_trade_pct / stop distance`` -- lose at most this share of
  equity if the stop is hit (off when the percentage is 0),
* ``equity * vol_target_pct / annual volatility`` -- each position contributes
  at most this much annualised volatility (off when 0),

scaled by the drawdown exposure multiplier. ``allocate_entries`` then applies
the caps that depend on the rest of the book: strategy budgets, capital, and
the number of new positions.
"""
import logging
import math
from dataclasses import dataclass
from typing import (Any, Dict, Iterable, List, Mapping, Optional, Sequence,
                    Tuple)

import numpy as np

logger = logging.getLogger(__name__)

TRADING_DAYS_PER_YEAR = 252


@dataclass(frozen=True)
class SizingPolicy:
    """How large one position may be, as fractions of account equity."""
    size_pct: float
    risk_per_trade_pct: float = 0.0
    vol_target_pct: float = 0.0
    exposure: float = 1.0


@dataclass(frozen=True)
class Candidate:
    """One potential entry, best first. ``item`` is returned untouched."""
    item: Any
    symbol: str
    strategy: str
    price: float
    stop_price: Optional[float] = None
    annual_vol: Optional[float] = None


def _positive(value: Optional[float]) -> bool:
    return value is not None and math.isfinite(value) and value > 0


def strategy_budgets(equity: float, enabled: Sequence[str],
                     allocation: Mapping[str, Optional[float]]) -> Dict[str, float]:
    """Notional cap per enabled strategy.

    Explicit weights are used as given and unweighted strategies share what is
    left. A weight of 0 (or less) means no capital. Weights that sum above 1
    are scaled down to 1, so the strategies cannot jointly claim more than the
    account holds. With no weights at all equity is split evenly.
    """
    weights = {s: max(float(w), 0.0) for s in enabled
               if (w := allocation.get(s)) is not None}
    if not any(weights.values()):
        return {s: equity / len(enabled) for s in enabled}
    total = sum(weights.values())
    if total > 1.0 + 1e-9:
        logger.warning("Strategy allocation weights sum to %.2f — scaled to 1",
                       total)
        weights = {s: w / total for s, w in weights.items()}
        total = 1.0
    unweighted = [s for s in enabled if s not in weights]
    share = (1.0 - total) / len(unweighted) if unweighted else 0.0
    return {s: equity * weights.get(s, share) for s in enabled}


def annualized_volatility(closes: Iterable[float],
                          lookback: int = 20) -> Optional[float]:
    """Annualised volatility of the last ``lookback`` daily log returns."""
    prices = np.asarray(list(closes), dtype=float)[-(lookback + 1):]
    if len(prices) < lookback + 1 or not np.all(np.isfinite(prices)) \
            or np.any(prices <= 0):
        return None
    vol = float(np.std(np.diff(np.log(prices)), ddof=1)
                * math.sqrt(TRADING_DAYS_PER_YEAR))
    return vol if vol > 0 else None


def position_notional(equity: float, policy: SizingPolicy, *, price: float,
                      stop_price: Optional[float] = None,
                      annual_vol: Optional[float] = None) -> float:
    """Target notional for one position before book-level caps.

    A cap whose input is missing (no stop, unknown volatility) is not applied:
    the equal-weight size still bounds the position.
    """
    size = equity * policy.size_pct
    if policy.risk_per_trade_pct > 0 and _positive(stop_price):
        distance = abs(price - float(stop_price or 0)) / price
        if distance > 0:
            size = min(size, equity * policy.risk_per_trade_pct / distance)
    if policy.vol_target_pct > 0 and _positive(annual_vol):
        size = min(size, equity * policy.vol_target_pct / float(annual_vol or 1))
    return max(size * policy.exposure, 0.0)


def allocate_entries(candidates: Sequence[Candidate], policy: SizingPolicy, *,
                     equity: float, capital: float, max_new: int,
                     budgets: Mapping[str, float], used: Mapping[str, float],
                     per_position_cap: Optional[float] = None,
                     ) -> List[Tuple[Any, int]]:
    """Whole-share allocations for up to ``max_new`` candidates, in order.

    A candidate that cannot be sized (budget spent, price above the available
    notional, unusable price) does not consume a slot; the next one is tried.
    A strategy missing from ``budgets`` may use the full equity.
    """
    spent = dict(used)
    allocations: List[Tuple[Any, int]] = []
    for cand in candidates:
        if len(allocations) >= max_new or capital <= 0:
            break
        if not _positive(cand.price):
            logger.warning("Skipping %s: unusable price %r", cand.symbol,
                           cand.price)
            continue
        available = budgets.get(cand.strategy, equity) - spent.get(
            cand.strategy, 0.0)
        if available <= 0:
            logger.info("Skipping %s (%s): strategy budget exhausted "
                        "($%.2f remaining)", cand.symbol, cand.strategy,
                        available)
            continue
        notional = min(
            position_notional(equity, policy, price=cand.price,
                              stop_price=cand.stop_price,
                              annual_vol=cand.annual_vol),
            available, capital,
            math.inf if per_position_cap is None else per_position_cap)
        shares = int(notional / cand.price)
        if shares < 1:
            logger.info("Skipping %s: $%.2f does not buy one share at $%.2f",
                        cand.symbol, notional, cand.price)
            continue
        allocations.append((cand.item, shares))
        cost = shares * cand.price
        spent[cand.strategy] = spent.get(cand.strategy, 0.0) + cost
        capital -= cost
    return allocations
