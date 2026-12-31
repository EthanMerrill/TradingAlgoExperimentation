"""Persists what a trading session did: metadata and per-strategy performance.

Recording is best-effort — a storage failure is logged and never fails the
trading cycle that produced the data.
"""
import logging
from datetime import datetime
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

from config import globalConfig
from storage import storage
from utils.calendar import to_eastern

logger = logging.getLogger(__name__)

DEFAULT_STRATEGY = 'rsi_mean_reversion'
ALL_TRADES = 100_000


def save_session(metadata: Dict[str, Any], *, dry_run: bool,
                 account_info: Dict[str, Any], backtest_count: int,
                 trading_summary: Mapping[str, Any]) -> None:
    """Complete ``metadata`` (mutated) with the session's outcome and save it."""
    metadata['backtest_count'] = backtest_count
    metadata['portfolio_value'] = account_info.get('equity', 0)
    metadata['long_market_value'] = account_info.get('long_market_value', 0)
    metadata['short_market_value'] = account_info.get('short_market_value', 0)
    metadata['dry_run'] = dry_run
    # Flatten trading_summary into individual columns
    for key, value in trading_summary.items():
        metadata[f'trading_{key}'] = value
    try:
        storage.save_metadata(
            metadata, datetime.now().strftime('%Y%m%d_%H%M%S'))
    except (ValueError, TypeError, KeyError) as e:
        logger.error("Error saving session results: %s", e)


def save_strategy_performance(account_info: Mapping[str, Any],
                              positions: Optional[Iterable[Any]],
                              budgets_for: Callable[[float], Mapping[str, float]]) -> None:
    """Upsert today's performance row of every enabled strategy.

    ``budgets_for(equity)`` returns the notional budget per strategy.

    Skipped when the broker returned no equity: the row would replace the
    day's real snapshot with zeros.
    """
    try:
        equity = account_info.get('equity')
        if not equity:
            logger.warning(
                "Account equity unavailable — keeping the previous strategy "
                "performance snapshot")
            return
        records = build_strategy_performance(
            float(equity), positions, budgets_for(float(equity)),
            _realized_by_strategy())
        if not records:
            return
        snapshot_date = records[0]['snapshot_date']
        if storage.save_strategy_performance(records, snapshot_date):
            logger.info(
                "📊 Saved strategy performance snapshot (%d strategies, %s)",
                len(records), snapshot_date)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logger.warning(
            "Strategy performance snapshot failed (non-fatal): %s", e)


def build_strategy_performance(equity: float,
                               positions: Optional[Iterable[Any]],
                               budgets: Mapping[str, float],
                               realized: Optional[Mapping[str, float]] = None) -> List[Dict[str, Any]]:
    """One performance record per enabled strategy for today's ET date.

      * open_market_value — Σ current_price × |quantity| over open positions
      * unrealized_pnl    — Σ (current − entry) × quantity (negative qty =
                            short, so the sign works out naturally)
      * realized_pnl      — Σ realized_return × entry_price × |quantity|
                            over all closed trades. ``realized`` gives the
                            totals; without it the in-memory book is used,
                            which only keeps the most recent trades.

    Strategies with no positions still get a row (zero P&L) so the daily
    series never has gaps for an enabled strategy.
    """
    by_strategy: Dict[str, List[Any]] = {}
    for position in positions or []:
        name = getattr(position, 'strategy_name', DEFAULT_STRATEGY)
        by_strategy.setdefault(name, []).append(position)

    snapshot_date = to_eastern().date().isoformat()
    allocation = globalConfig.STRATEGY_ALLOCATION or {}
    records = []
    for name in globalConfig.STRATEGIES_ENABLED or [DEFAULT_STRATEGY]:
        weight = allocation.get(name)
        records.append({
            'snapshot_date': snapshot_date,
            'strategy_name': name,
            'equity': equity,
            'allocation_weight': None if weight is None else float(weight),
            'budget_notional': budgets.get(name),
            **_totals(by_strategy.get(name, [])),
        })
        if realized is not None:
            records[-1]['realized_pnl'] = realized.get(name, 0.0)
    return records


def _realized_by_strategy() -> Optional[Dict[str, float]]:
    """Cumulative realized P&L per strategy from every stored closed trade."""
    rows = storage.load_closed_trades(ALL_TRADES)
    if not isinstance(rows, list):
        return None
    totals: Dict[str, float] = {}
    for row in rows:
        try:
            pnl = (float(row['realized_return']) * float(row['entry_price'])
                   * abs(float(row['quantity'])))
        except (KeyError, TypeError, ValueError):
            continue
        name = row.get('strategy_name') or DEFAULT_STRATEGY
        totals[name] = totals.get(name, 0.0) + pnl
    return totals


def _totals(positions: Iterable[Any]) -> Dict[str, Any]:
    """Sum one strategy's positions, skipping any with incomplete numbers."""
    open_count = 0
    market_value = unrealized = realized = 0.0
    for position in positions:
        closed = getattr(position, 'closed', False)
        open_count += not closed
        try:
            quantity = float(position.quantity)
            entry = float(position.entry_price)
            if closed:
                realized_return = getattr(position, 'realized_return', None)
                if realized_return is not None:
                    realized += float(realized_return) * entry * abs(quantity)
            else:
                current = float(position.current_price)
                market_value += current * abs(quantity)
                unrealized += (current - entry) * quantity
        except (TypeError, ValueError, AttributeError):
            continue
    return {
        'open_positions': open_count,
        'open_market_value': market_value,
        'unrealized_pnl': unrealized,
        'realized_pnl': realized,
    }
