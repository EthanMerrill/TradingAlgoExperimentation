"""Settings for the weekly evaluation, read from ``config.EVALUATION``.

``config.EVALUATION`` is the optional "evaluation" object of the environment
JSON.  A missing, unknown or out-of-range value keeps the safe default and is
logged, so a typo can never switch the allocator on or widen its limits.
"""
import logging
import os
from dataclasses import dataclass, field, fields
from typing import Any, Dict, Mapping, Tuple

from quant.allocation import RULES

logger = logging.getLogger(__name__)

MODES = ("off", "shadow", "active")
_DEFAULT_EXPECTATIONS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "config", "strategy_expectations.json")
_DEFAULT_HISTORY = os.path.join(os.path.dirname(_DEFAULT_EXPECTATIONS), "strategy_history.csv")

# Allowed (low, high) range of every numeric setting.
_RANGES: Dict[str, Tuple[float, float]] = {
    "min_trades": (10, 10_000),
    "min_weeks": (2, 520),
    "lookback_weeks": (13, 520),
    "expectation_haircut": (0.0, 1.0),
    "prior_trades": (1, 10_000),
    "trade_correlation": (0.0, 1.0),
    "watch_evidence": (2.0, 1e6),
    "degraded_evidence": (10.0, 1e6),
    "watch_multiplier": (0.5, 1.0),
    "degraded_multiplier": (0.0, 1.0),
    "multiplier_floor": (0.0, 1.0),
    "drawdown_tolerance": (1.0, 10.0),
    "max_weekly_change": (0.0, 0.5),
}


@dataclass(frozen=True)
class EvaluationSettings:  # pylint: disable=too-many-instance-attributes
    """All tunables of the health monitor and the allocator."""

    mode: str = "shadow"
    expectations_path: str = _DEFAULT_EXPECTATIONS

    # -- health --
    min_trades: int = 20            # below this: insufficient_data
    min_weeks: int = 4              # distinct exit weeks needed as well
    lookback_weeks: int = 52        # only trades closed in this window count
    expectation_haircut: float = 0.5  # live is held to this share of research
    prior_trades: int = 50          # weight of the prior in the shrunk edge
    trade_correlation: float = 0.3  # assumed between trades closed together
    watch_evidence: float = 5.0     # false-alarm chance <= 1/5 per window
    degraded_evidence: float = 20.0  # false-alarm chance <= 1/20 per window
    watch_multiplier: float = 0.75  # lowest multiplier while on watch
    degraded_multiplier: float = 0.5  # highest multiplier once degraded
    multiplier_floor: float = 0.25
    drawdown_tolerance: float = 1.5  # watch beyond this x expected drawdown

    # -- allocator --
    max_weekly_change: float = 0.2  # relative change of a weight per week
    # Which of ``quant.allocation.RULES`` moves capital between strategies.
    allocation_rule: str = "fixed"
    history_path: str = _DEFAULT_HISTORY  # backtest returns before live ones exist
    # {strategy: {"min": w, "max": w}}; default min = floor x base, max = base
    limits: Mapping[str, Mapping[str, float]] = field(default_factory=dict)

    @classmethod
    def from_config(cls, config: Any) -> "EvaluationSettings":
        """Parse and validate ``config.EVALUATION``."""
        raw = getattr(config, "EVALUATION", None)
        if not isinstance(raw, dict):
            return cls()
        known = {f.name: f for f in fields(cls)}
        values: Dict[str, Any] = {}
        for key, value in raw.items():
            if key not in known or not _valid(key, value):
                logger.warning("Ignoring evaluation setting %s=%r", key, value)
                continue
            values[key] = (int(value) if known[key].type in (int, "int")
                           else value)
        return cls(**values)


def _valid(key: str, value: Any) -> bool:
    if key == "mode":
        return value in MODES
    if key == "allocation_rule":
        return value in RULES
    if key in ("expectations_path", "history_path"):
        return isinstance(value, str) and bool(value)
    if key == "limits":
        return isinstance(value, dict) and all(
            isinstance(bounds, dict) and set(bounds) <= {"min", "max"}
            and all(_is_number(w) and 0.0 <= w <= 1.0 for w in bounds.values())
            for bounds in value.values())
    low, high = _RANGES[key]
    return _is_number(value) and low <= value <= high


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)
