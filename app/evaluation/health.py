"""Live-versus-expected health monitor for one strategy.

The question asked every week is "is the live edge per trade worse than half
(``expectation_haircut``) of what research promised?".  The haircut is there
because published and backtested edges routinely shrink out of sample.

Repeated weekly looks
---------------------
An ordinary p-value checked 52 times a year raises false alarms far above its
nominal rate.  Instead the monitor tracks an *e-value*: a likelihood ratio of
"worse by g standard deviations" against "at least the haircut edge",
averaged over several g.  While the strategy is fine this is a
supermartingale, so by Ville's inequality the chance it EVER reaches 1/a in a
window is at most a, however often it is looked at.  Status thresholds are
therefore 5 (watch, <= 20%) and 20 (degraded, <= 5%).

Trades closing in the same ISO week share market risk, so each week counts as
one observation whose size is discounted for correlation.  Approximations:
returns are treated as Gaussian with the larger of the researched and live
std, weekly z-scores are clipped at +/-3, and the look-back window rolls.
tests/test_evaluation_health.py measures the resulting error rates.
"""
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from evaluation import metrics
from evaluation.performance import Trade, as_number
from evaluation.settings import EvaluationSettings

INSUFFICIENT = "insufficient_data"
HEALTHY = "healthy"
WATCH = "watch"
DEGRADED = "degraded"

# Shortfalls (in per-trade standard deviations) the evidence averages over.
_SHORTFALLS = (0.1, 0.2, 0.4)
_MAX_Z = 3.0
_MIN_DRAWDOWN_DAYS = 20


@dataclass(frozen=True)
class Expectation:
    """What research says a strategy should do, NET of costs.

    Returns are fractions of entry notional per trade; ``max_drawdown`` is a
    positive fraction of the capital allocated to the strategy.
    """

    win_rate: float
    mean_return: float
    std_return: float
    max_drawdown: float

    @classmethod
    def parse(cls, raw: Any) -> "Expectation":
        """Build from one JSON entry; raises ValueError when unusable."""
        if not isinstance(raw, Mapping):
            raise ValueError("entry is not an object")
        values = {}
        for name in ("win_rate", "mean_return", "std_return", "max_drawdown"):
            number = as_number(raw.get(name))
            if number is None:
                raise ValueError(f"{name} is missing or not a number")
            values[name] = number
        if not 0.0 <= values["win_rate"] <= 1.0:
            raise ValueError("win_rate must be a fraction between 0 and 1")
        if abs(values["mean_return"]) >= 1.0:
            raise ValueError("mean_return must be a fraction, not a percentage")
        if not 0.0 < values["std_return"] < 5.0:
            raise ValueError("std_return must be a positive fraction")
        if not 0.0 < values["max_drawdown"] <= 1.0:
            raise ValueError("max_drawdown must be a fraction in (0, 1]")
        return cls(**values)


def load_expectations(path: str) -> Tuple[Dict[str, Expectation], List[str]]:
    """Read the expectations file; problems are returned, never raised.

    Schema: ``{"version": 1, "strategies": {"<registry key>": {"win_rate",
    "mean_return", "std_return", "max_drawdown", ...}}}``.  Extra keys such as
    ``source``, ``period`` or ``n_trades`` are welcome as documentation.
    """
    try:
        with open(path, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
    except FileNotFoundError:
        return {}, ["expectations file not found"]
    except (OSError, ValueError) as exc:
        return {}, [f"expectations file unreadable: {exc}"]
    entries = raw.get("strategies") if isinstance(raw, dict) else None
    if not isinstance(entries, dict) or raw.get("version") != 1:
        return {}, ["expectations file must have version 1 and 'strategies'"]
    out: Dict[str, Expectation] = {}
    issues: List[str] = []
    for name, entry in entries.items():
        try:
            out[name] = Expectation.parse(entry)
        except ValueError as exc:
            issues.append(f"expectation for {name} ignored: {exc}")
    return out, issues


@dataclass(frozen=True)
class LiveData:
    """Everything observed about one strategy before the evaluation date."""

    trades: Sequence[Trade] = ()  # any age; the look-back is applied here
    excluded: Mapping[str, int] = field(default_factory=Counter)
    daily_returns: Sequence[float] = ()
    open_returns: Sequence[float] = ()


@dataclass(frozen=True)
class HealthReport:  # pylint: disable=too-many-instance-attributes
    """Verdict for one strategy; ``None`` means "could not be computed"."""

    strategy: str
    status: str
    multiplier: float
    reason: str
    n_trades: int = 0
    n_weeks: int = 0
    n_excluded: int = 0
    excluded: Dict[str, int] = field(default_factory=dict)
    win_rate: Optional[float] = None
    # Chance of this few wins if the expected win rate were true.  For the
    # reader only: not corrected for repeated looks, never drives the status.
    win_rate_probability: Optional[float] = None
    mean_return: Optional[float] = None
    std_return: Optional[float] = None
    benchmark_return: Optional[float] = None  # haircut expectation tested
    shrunk_return: Optional[float] = None
    evidence: Optional[float] = None          # e-value: larger = worse
    max_drawdown: Optional[float] = None
    current_drawdown: Optional[float] = None
    n_days: int = 0
    n_open: int = 0
    open_mean_return: Optional[float] = None


def _weekly_clusters(trades: Sequence[Trade]) -> Tuple[np.ndarray, np.ndarray]:
    """Mean return and number of trades for each exit ISO week."""
    weeks: Dict[Tuple[int, int], List[float]] = {}
    for trade in trades:
        weeks.setdefault(trade.exit_date.isocalendar()[:2], []).append(trade.ret)
    ordered = [weeks[key] for key in sorted(weeks)]
    return (np.array([np.mean(w) for w in ordered], dtype=float),
            np.array([len(w) for w in ordered], dtype=float))


def effective_counts(counts: np.ndarray, correlation: float) -> np.ndarray:
    """Independent-trade equivalent of ``counts`` equally correlated trades."""
    return counts / (1.0 + (counts - 1.0) * correlation)


def shortfall_evidence(means: np.ndarray, n_eff: np.ndarray, benchmark: float,
                       std: float) -> float:
    """E-value against "true mean >= benchmark" (1 = none, 20 = strong)."""
    z = np.clip((means - benchmark) / std * np.sqrt(n_eff), -_MAX_Z, _MAX_Z)
    log_ratios = []
    for shortfall in _SHORTFALLS:
        shift = shortfall * np.sqrt(n_eff)
        log_ratios.append(float(np.sum(-shift * z - shift ** 2 / 2.0)))
    return float(np.mean(np.exp(np.minimum(log_ratios, 50.0))))


def binomial_tail(wins: int, n: int, win_rate: float) -> float:
    """P(at most ``wins`` successes in ``n`` trials)."""
    return min(1.0, sum(
        math.comb(n, k) * win_rate ** k * (1.0 - win_rate) ** (n - k)
        for k in range(wins + 1)))


def assess(strategy: str, live: LiveData, expectation: Optional[Expectation],
           as_of: date, settings: EvaluationSettings) -> HealthReport:
    """Compare a strategy's live record with its research expectation."""
    trades = [t for t in live.trades
              if (as_of - t.exit_date).days <= 7 * settings.lookback_weeks]
    returns = np.array([t.ret for t in trades], dtype=float)
    means, counts = _weekly_clusters(trades)
    observed: Dict[str, Any] = {
        "n_trades": len(trades),
        "n_weeks": int(counts.size),
        "n_excluded": int(sum(live.excluded.values())),
        "excluded": dict(live.excluded),
        "n_days": len(live.daily_returns),
        "n_open": len(live.open_returns),
    }
    if live.open_returns:
        observed["open_mean_return"] = float(np.mean(live.open_returns))
    if live.daily_returns:
        equity = metrics.equity_curve(live.daily_returns)
        observed["max_drawdown"] = metrics.max_drawdown(equity)
        observed["current_drawdown"] = float(1.0 - equity[-1] / equity.max())
    if returns.size:
        observed["win_rate"] = float(np.mean(returns > 0))
        observed["mean_return"] = float(returns.mean())
    if returns.size >= 2:
        observed["std_return"] = float(returns.std(ddof=1))

    if expectation is None:
        return HealthReport(strategy, INSUFFICIENT, 1.0,
                            "no research expectation to compare with", **observed)

    benchmark = settings.expectation_haircut * max(0.0, expectation.mean_return)
    observed["benchmark_return"] = benchmark
    shrunk = benchmark
    if returns.size:
        n_eff = effective_counts(counts, settings.trade_correlation)
        shrunk = float((np.sum(means * n_eff) + settings.prior_trades * benchmark)
                       / (n_eff.sum() + settings.prior_trades))
        std = max(expectation.std_return, observed.get("std_return", 0.0))
        observed["shrunk_return"] = shrunk
        observed["win_rate_probability"] = binomial_tail(
            int(np.sum(returns > 0)), returns.size, expectation.win_rate)
        observed["evidence"] = shortfall_evidence(means, n_eff, benchmark, std)

    status, reason, multiplier = _verdict(observed, shrunk, expectation, settings)
    return HealthReport(strategy, status, multiplier, reason, **observed)


def _verdict(observed: Mapping[str, Any], shrunk: float,
             expectation: Expectation,
             settings: EvaluationSettings) -> Tuple[str, str, float]:
    """Status, a one-line reason and the capital multiplier.

    The evidence decides IF capital is cut, the shrunk edge by how much.
    """
    n_trades, n_weeks = observed["n_trades"], observed["n_weeks"]
    enough = n_trades >= settings.min_trades and n_weeks >= settings.min_weeks
    evidence = observed.get("evidence") or 0.0
    benchmark = observed["benchmark_return"]
    ratio = shrunk / benchmark if benchmark > 0 else 0.0
    if enough and evidence >= settings.degraded_evidence:
        return (DEGRADED, "strong evidence that trades earn less than expected",
                max(settings.multiplier_floor,
                    min(ratio, settings.degraded_multiplier)))

    # Drawdown rests on few, dependent days, so it can only raise a watch.  It
    # is the current one, so the watch ends when the strategy recovers.
    drawdown = observed.get("current_drawdown") or 0.0
    if (observed["n_days"] >= _MIN_DRAWDOWN_DAYS and drawdown
            > settings.drawdown_tolerance * expectation.max_drawdown):
        return (WATCH, "drawdown is well beyond the researched maximum",
                settings.watch_multiplier)
    if enough and evidence >= settings.watch_evidence:
        return (WATCH, "some evidence that trades earn less than expected",
                min(1.0, max(ratio, settings.watch_multiplier)))
    if not enough:
        return INSUFFICIENT, (
            f"{n_trades} usable trades in {n_weeks} weeks; need "
            f"{settings.min_trades} in {settings.min_weeks}"), 1.0
    return HEALTHY, "no meaningful evidence of a shortfall", 1.0
