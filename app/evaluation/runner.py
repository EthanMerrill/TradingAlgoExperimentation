"""Weekly evaluation entry point: load, assess, allocate, persist, log."""
import logging
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence

import pandas as pd

from evaluation import allocator, health, history, performance
from evaluation.settings import EvaluationSettings
from quant.allocation import RULES

logger = logging.getLogger(__name__)

# Far more than the 500 the position book keeps; one look-back window's worth.
_TRADE_LIMIT = 5000


def iso_week(day: date) -> str:
    """'2026-W07' — sorts chronologically."""
    year, week, _ = day.isocalendar()
    return f"{year}-W{week:02d}"


def run_weekly_evaluation(storage: Any, config: Any,
                          as_of: Optional[date] = None) -> Dict[str, Any]:
    """Evaluate every enabled strategy once per ISO week; never raises.

    Safe to call on every trading cycle: the first call of a week computes and
    stores the evaluation from data up to the end of the PREVIOUS week, later
    calls return the stored one.  ``status`` in the result is ``computed``,
    ``cached``, ``skipped`` (switched off / storage unavailable) or ``error``.
    """
    try:
        return _run(storage, config, _as_date(as_of))
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.exception("Weekly evaluation failed (trading is unaffected)")
        return {"status": "error", "reason": str(exc), "strategies": []}


def _as_date(as_of: Any) -> date:
    if as_of is None:
        return datetime.now(timezone.utc).date()
    return as_of.date() if isinstance(as_of, datetime) else as_of


def _run(storage: Any, config: Any, as_of: date) -> Dict[str, Any]:
    settings = EvaluationSettings.from_config(config)
    week = iso_week(as_of)
    result: Dict[str, Any] = {
        "iso_week": week, "mode": settings.mode, "strategies": [], "issues": []}
    if settings.mode == "off":
        return {**result, "status": "skipped", "reason": "evaluation is off"}

    stored = storage.load_strategy_evaluations(weeks=2)
    if not isinstance(stored, list):
        return {**result, "status": "skipped",
                "reason": "evaluation storage is unavailable"}
    this_week = [r for r in stored if r.get("iso_week") == week]
    if this_week:
        return {**result, "status": "cached", "mode": this_week[0].get("mode"),
                "strategies": this_week}
    trade_rows = storage.load_closed_trades(_TRADE_LIMIT)
    if not isinstance(trade_rows, list):
        return {**result, "status": "skipped",
                "reason": "closed trades could not be read"}

    base = allocator.base_weights(config)
    cutoff = as_of - timedelta(days=as_of.weekday())  # Monday of this week
    trades = performance.collect_trades(trade_rows, cutoff)
    snapshots = storage.load_strategy_performance()
    since = cutoff - timedelta(weeks=settings.lookback_weeks)
    daily = {name: performance.daily_returns(
        snapshots, name, cutoff, since, trades.unpriced_exits.get(name, ()))
        for name in base}
    open_returns = _open_returns(storage)
    expectations, issues = health.load_expectations(settings.expectations_path)

    reports = {}
    for name in base:
        live = health.LiveData(
            trades=trades.trades.get(name, []),
            excluded=trades.excluded.get(name, {}),
            daily_returns=daily[name]["ret"].tolist(),
            open_returns=open_returns.get(name, []))
        reports[name] = health.assess(
            name, live, expectations.get(name), cutoff, settings)

    returns = pd.DataFrame({
        name: frame.loc[frame["single_session"], "ret"]
        for name, frame in daily.items()})
    modelled, problems = history.load_history(settings.history_path)
    issues = issues + problems
    track = history.spliced_returns(returns, modelled)
    track = track[track.index < pd.Timestamp(cutoff)]
    active = settings.mode == "active"
    earlier = [r for r in stored if str(r.get("iso_week")) < week]
    latest = max((str(r["iso_week"]) for r in earlier), default=None)
    previous = allocator.weight_ratios(
        [r for r in earlier if r["iso_week"] == latest],
        "applied_weight" if active else "recommended_weight")
    weights = allocator.recommend_weights(
        base, {n: r.multiplier for n, r in reports.items()}, previous,
        track, settings)

    rows = [_row(week, cutoff, settings, report, expectations.get(name),
                 base[name], weights[name], returns[name].dropna(), issues)
            for name, report in reports.items()]
    _add_allocation_details(rows, base, track)
    persisted = storage.save_strategy_evaluations(rows) is True
    _log(rows, issues, persisted)
    return {**result, "status": "computed", "strategies": rows,
            "issues": issues, "persisted": persisted}


def _add_allocation_details(rows: List[Dict[str, Any]], base: Mapping[str, float],
                            track: pd.DataFrame) -> None:
    """Record each strategy's score and what every allocation rule would do.

    Rules that are not in use are recorded too: after some months this is a
    record of their results that no backtest could have been fitted to.
    """
    score = history.scores(track)
    candidates = {rule: allocator.rule_weights(rule, base, track) for rule in RULES}
    for row in rows:
        name = row["strategy_name"]
        row["details"]["score"] = score.get(name)
        row["details"]["n_track_days"] = int(track[name].notna().sum())
        row["details"]["rule_weights"] = {
            rule: round(weights[name], 4) for rule, weights in candidates.items()}


def _open_returns(storage: Any) -> Dict[str, List[float]]:
    """Unrealized return of each open position, by strategy (context only)."""
    frame = storage.get_latest_positions_df(openPosition=True)
    out: Dict[str, List[float]] = {}
    if not isinstance(frame, pd.DataFrame):
        return out
    for row in frame.to_dict("records"):
        entry = performance.as_number(row.get("entry_price"))
        price = performance.as_number(row.get("current_price"))
        if not entry or entry <= 0 or price is None:
            continue
        sign = -1.0 if row.get("side") == "short" else 1.0
        out.setdefault(str(row.get("strategy_name")), []).append(
            sign * (price - entry) / entry)
    return out


def _row(week: str, cutoff: date, settings: EvaluationSettings,
         report: health.HealthReport, expectation: Optional[health.Expectation],
         base: float, recommended: float, daily: pd.Series,
         issues: List[str]) -> Dict[str, Any]:
    """One ``strategy_evaluations`` row; ``details`` holds the full audit trail."""
    return {
        "iso_week": week,
        "data_before": cutoff.isoformat(),
        "strategy_name": report.strategy,
        "mode": settings.mode,
        "status": report.status,
        "reason": report.reason,
        "n_trades": report.n_trades,
        "n_excluded": report.n_excluded,
        "win_rate": report.win_rate,
        "expected_win_rate": expectation.win_rate if expectation else None,
        "mean_return": report.mean_return,
        "expected_mean_return": expectation.mean_return if expectation else None,
        "shrunk_return": report.shrunk_return,
        "evidence": report.evidence,
        "multiplier": report.multiplier,
        "base_weight": base,
        "recommended_weight": recommended,
        "applied_weight": recommended if settings.mode == "active" else base,
        "details": {
            "health": asdict(report),
            "expectation": asdict(expectation) if expectation else None,
            "settings": asdict(settings),
            "daily_vol": float(daily.std()) if len(daily) > 1 else None,
            "n_daily_returns": len(daily),
            "issues": issues,
        },
    }


def _log(rows: Sequence[Mapping[str, Any]], issues: List[str],
         persisted: bool) -> None:
    for issue in issues:
        logger.warning("Weekly evaluation: %s", issue)
    for row in rows:
        logger.info(
            "Weekly evaluation %s [%s] %s: %s (%d trades, %d excluded; %s), "
            "weight base %.3f, recommended %.3f, applied %.3f",
            row["iso_week"], row["mode"], row["strategy_name"], row["status"],
            row["n_trades"], row["n_excluded"], row["reason"],
            row["base_weight"], row["recommended_weight"], row["applied_weight"])
    if not persisted:
        logger.error("Weekly evaluation was NOT saved; it will be retried on "
                     "the next cycle")
