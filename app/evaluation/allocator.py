"""Weekly strategy weights: configured base x health, with a mild risk tilt.

By default a strategy's configured weight is also its hard maximum, so the
allocator can only take risk OFF; what it removes stays in cash.  Raising the
"max" limit of a strategy lets the risk tilt move capital to it, but total
exposure never exceeds the configured total.
"""
import logging
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from evaluation.performance import as_number
from evaluation.settings import EvaluationSettings
from execution.sizing import strategy_budgets

logger = logging.getLogger(__name__)

_MIN_TILT_DAYS = 60     # shared daily returns needed before any risk tilt
_HALF_TRUST_DAYS = 252  # days at which estimates get half of ``risk_tilt``


def base_weights(config: Any) -> Dict[str, float]:
    """Configured weight per enabled strategy, by the engine's own rules."""
    enabled = getattr(config, "STRATEGIES_ENABLED", None)
    if not isinstance(enabled, (list, tuple)) or not enabled:
        enabled = ["rsi_mean_reversion"]
    allocation = getattr(config, "STRATEGY_ALLOCATION", None)
    return strategy_budgets(
        1.0, enabled, allocation if isinstance(allocation, dict) else {})


def risk_tilted_weights(base: Mapping[str, float], returns: pd.DataFrame,
                        settings: EvaluationSettings) -> Dict[str, float]:
    """Base weights pulled part of the way toward equal risk contribution.

    The equal-risk target is ``1 / (vol x average correlation)``, scaled to
    the base total.  The pull grows with the number of shared days and never
    exceeds ``risk_tilt``; without enough data the base is returned unchanged.
    """
    names = [n for n, w in base.items() if w > 0]
    if len(names) < 2 or not set(names) <= set(returns.columns):
        return dict(base)
    shared = returns[names].dropna()
    vols = shared.std().to_numpy()
    if len(shared) < _MIN_TILT_DAYS or not (vols > 1e-9).all():
        return dict(base)
    trust = settings.risk_tilt * len(shared) / (len(shared) + _HALF_TRUST_DAYS)
    correlation = np.clip(np.corrcoef(shared.to_numpy(), rowvar=False), 0.0, 1.0)
    target = 1.0 / (vols * correlation.mean(axis=1))
    target *= sum(base[n] for n in names) / target.sum()
    out = dict(base)
    for name, equal_risk in zip(names, target):
        out[name] = (1.0 - trust) * base[name] + trust * float(equal_risk)
    return out


def recommend_weights(base: Mapping[str, float],
                      multipliers: Mapping[str, float],
                      previous_ratio: Mapping[str, float],
                      returns: pd.DataFrame,
                      settings: EvaluationSettings) -> Dict[str, float]:
    """Next weights: tilt, health multiplier, weekly step limit, hard limits.

    ``previous_ratio`` is last week's weight divided by last week's base (1.0
    if unknown), so editing the configured base takes effect at once and only
    the evaluation's own adjustments are rate limited.  Hard limits win over
    the step limit.
    """
    tilted = risk_tilted_weights(base, returns, settings)
    step = settings.max_weekly_change
    out: Dict[str, float] = {}
    for name, weight in base.items():
        previous = weight * previous_ratio.get(name, 1.0)
        target = tilted[name] * multipliers.get(name, 1.0)
        target = min(max(target, previous * (1.0 - step)), previous * (1.0 + step))
        limits = settings.limits.get(name, {})
        high = limits.get("max", weight)
        low = min(limits.get("min", settings.multiplier_floor * weight), high)
        out[name] = min(max(target, low), high)

    # Raised limits may shift capital between strategies, never add leverage.
    excess = sum(out.values()) - sum(base.values())
    raised = {n: out[n] - base[n] for n in base if out[n] > base[n]}
    if excess > 0 and raised:
        scale = min(1.0, excess / sum(raised.values()))
        for name, extra in raised.items():
            out[name] -= extra * scale
    return {name: round(weight, 6) for name, weight in out.items()}


def weight_ratios(rows: Optional[Sequence[Mapping[str, Any]]],
                  column: str) -> Dict[str, float]:
    """``column`` / base_weight for each strategy of one stored evaluation."""
    ratios: Dict[str, float] = {}
    for row in rows or []:
        base, weight = as_number(row.get("base_weight")), as_number(row.get(column))
        if base and base > 0 and weight is not None and weight > 0:
            ratios[str(row.get("strategy_name"))] = weight / base
    return ratios


def current_weights(storage: Any, config: Any) -> Dict[str, float]:
    """Weights the engine should size with right now; never raises.

    Shadow/off mode, no stored evaluation, or any failure gives the configured
    base weights.  In active mode the latest evaluation made in active mode is
    applied to the CURRENT base, so switching back to shadow is immediate.
    """
    base = base_weights(config)
    try:
        settings = EvaluationSettings.from_config(config)
        if settings.mode != "active":
            return base
        rows = storage.load_strategy_evaluations(weeks=1)
        if not isinstance(rows, list):
            return base
        ratios = weight_ratios(
            [r for r in rows if r.get("mode") == "active"], "applied_weight")
        return {
            name: min(weight * ratios.get(name, 1.0),
                      settings.limits.get(name, {}).get("max", weight))
            for name, weight in base.items()}
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.error("Evaluated weights unavailable, using base weights: %s", exc)
        return base
