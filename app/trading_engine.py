"""
Trading execution module.
Handles order placement, position management, and portfolio updates.
"""
import logging
import time
from dataclasses import asdict, dataclass, fields, replace
# pylint: disable=broad-exception-caught
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import (OrderClass, OrderSide, OrderType,
                                  QueryOrderStatus, TimeInForce)
from alpaca.trading.requests import (GetOrdersRequest, LimitOrderRequest,
                                     MarketOrderRequest, StopLossRequest,
                                     TakeProfitRequest)
from data_provider import data_provider
from evaluation.allocator import current_weights
from execution.rebalance import RebalanceExecutor
from execution.sizing import (Candidate, SizingPolicy, allocate_entries,
                              annualized_volatility, strategy_budgets)
from indicators import TechnicalIndicators
from risk import RiskGuard
from storage import storage
from order import TRIM_SIDE_TAG, Order, generate_client_order_id
from positions import Position, PositionsFetchError, PositionsManager
from utils import ensure_utc, utc_now
from utils.datetime_ import get_session
from utils.calendar import US_EASTERN, is_regular_trading_hours  # type: ignore
from strategies.base import StrategyContext
from strategies.registry import get_strategy
from strategies.base import BacktestResult
from strategies.rsi import RSIStrategy

from config import globalConfig  # type: ignore

logger = logging.getLogger(__name__)

# Alpaca order statuses that mean the order is no longer reserving shares.
# NOTE: 'pending_cancel' is intentionally EXCLUDED — the qty stays held until
# the cancel actually settles, which is the whole race we are guarding against.
_QTY_RELEASING_STATUSES = frozenset({
    'filled', 'canceled', 'cancelled', 'expired', 'replaced',
    'done_for_day', 'stopped', 'rejected',
})

# Alpaca statuses that mean the order no longer exists / holds no qty.
_TERMINAL_ORDER_STATUSES = frozenset({
    'filled', 'canceled', 'cancelled', 'expired', 'rejected', 'suspended',
    'done_for_day', 'stopped', 'replaced',
})

# Statuses where an existing protective order CANNOT be promptly cancelled and
# replaced:
#   * 'held'           — while the market is closed the cancel does not settle,
#                        so the shares stay reserved (`held_for_orders`) and a
#                        replacement is rejected with 40310000. During regular
#                        hours 'held' is the normal state of an OCO's stop leg
#                        and it cancels with its sibling, so it does not block.
#   * 'pending_cancel' — a cancel is already in flight; cancelling again fails
#                        with 42210000 and the qty is still reserved.
#   * 'pending_replace'— a replace is already in flight.
# Trying to cancel-and-replace in these states is what stripped protective
# orders off positions, so we skip the refresh entirely and keep what we have.
_UNREPLACEABLE_ORDER_STATUSES = frozenset({
    'held', 'pending_cancel', 'pending_replace',
})


def _parse_queued_at(value: Any) -> Optional[datetime]:
    """Parse a queued_at value (datetime or ISO string) into a UTC datetime."""
    if isinstance(value, datetime):
        return ensure_utc(value)
    if not isinstance(value, str) or not value:
        return None
    try:
        return ensure_utc(datetime.fromisoformat(
            value.replace('Z', '+00:00')))
    except ValueError:
        return None


def _status_str(value: Any) -> str:
    """Normalize an Alpaca status enum (or raw value) to a lowercase string."""
    if value is None:
        return ''
    return str(getattr(value, 'value', value)).lower()


def _is_insufficient_qty_error(exc: Exception) -> bool:
    """True when Alpaca rejects an order because held qty is not yet released.

    Matches the ``40310000`` API error code ("insufficient qty available for
    order").  This fires when a position's shares are still reserved by a
    just-cancelled protective order that has not settled yet.
    """
    if str(getattr(exc, 'code', '')) == '40310000':
        return True
    text = str(exc).lower()
    return 'insufficient qty' in text or '40310000' in text


def _strategy_is_portfolio(strategy_name: Optional[str]) -> bool:
    """True if a registered strategy rebalances a ranked basket (``portfolio``).

    Such positions are owned by the strategy's rebalance: no SL/TP brackets,
    no MAX_HOLD_DAYS, and they do not count against the per-symbol strategies'
    MAX_POSITIONS / MAX_NEW_POSITIONS_PER_DAY (their own budget caps them).
    """
    if not strategy_name:
        return False
    try:
        return get_strategy(strategy_name).execution_style == "portfolio"
    except ValueError:
        return False


def _storage_available() -> bool:
    """True if the storage backend can record a new position right now."""
    try:
        return bool(storage.is_available())
    except Exception:  # pylint: disable=broad-exception-caught
        return False


def _fmt_price(value: Any) -> str:
    return "none" if value is None else f"${float(value):.2f}"


def _strategy_is_bar_loop(strategy_name: str) -> bool:
    """True if a registered strategy runs on the bar loop (intraday)."""
    try:
        return get_strategy(strategy_name).execution_style == "bar_loop"
    except ValueError:
        return False


@dataclass
class TradingOpportunity:
    """Trading opportunity based on strategy results.

    The ``current_rsi``/``target_rsi_*``/``rsi_period`` fields are RSI-specific
    (used by the engine-native RSI cross path and the RSI-implied SL/TP calc)
    with neutral defaults so non-RSI strategies can construct opportunities
    without them.
    """
    symbol: str
    backtest_return: float
    alpha: float
    win_rate: float
    entry_price: float
    stop_loss_price: Optional[float]
    take_profit_price: Optional[float]
    current_rsi: float = 0.0
    target_rsi_lower: int = 0
    target_rsi_upper: int = 0
    rsi_period: int = 14
    num_trades: int = 0  # Number of trades in backtest for this symbol
    # Cross-symbol Z-score (alpha + sharpe + calmar, normalised)
    composite_score: float = 0.0
    direction: str = "long"  # "long" or "short"
    # Owning strategy (registry key). Defaults to the legacy RSI strategy so
    # existing callers/positions stay backward compatible.
    strategy_name: str = "rsi_mean_reversion"
    # Intraday (bar-loop) position — entry/exit managed by BarLoopEngine.
    intraday: bool = False
    # Buys more of a holding instead of opening one (rebalance add-on).
    add_to_existing: bool = False


# Dataclass field names of TradingOpportunity — used to reconstruct queued
# off-hours signals at flush time (extra/unknown keys are ignored).
_OPPORTUNITY_FIELDS = frozenset(f.name for f in fields(TradingOpportunity))


class TradingEngine:
    """Main trading execution engine."""

    # Wait (seconds) for a market ENTRY to fill before it is cancelled
    # (overridden by config ENTRY_FILL_WAIT_SECONDS). Entries are RTH-only, so
    # an unfilled one is slow routing, not a queued order: at the open Alpaca
    # paper took up to 14s to route, and the old 5s cancelled every buy.
    ENTRY_FILL_WAIT_SECONDS = 30.0
    # Fallback max wait for a cancelled entry order to reach a terminal status
    # (overridden by config ENTRY_CANCEL_SETTLE_SECONDS).
    ENTRY_CANCEL_SETTLE_SECONDS = 30.0
    # A watched (cancel-unsettled) entry older than this is logged at ERROR and
    # its cancel is re-attempted; it stays on the watch list.
    UNSETTLED_ENTRY_MAX_AGE_SECONDS = 30 * 60
    # Calendar days of bars fetched to estimate volatility for sizing.
    VOL_LOOKBACK_DAYS = 45

    def __init__(self):
        self.trading_client: Optional[TradingClient] = data_provider.trading_client
        # PositionsManager is injected after construction via
        # set_positions_manager() so that TradingAlgorithm and
        # TradingEngine share a single source of position state.
        self._positions_manager: Optional[PositionsManager] = None
        self._last_position_update: Optional[datetime] = None
        self.dry_run: bool = False
        # Entries may only be submitted during regular trading hours (RTH).
        # After-hours market/bracket orders queue, never fill within the
        # confirmation window, and get recorded at an estimated price — the
        # source of phantom positions. Unit tests disable this.
        self.enforce_rth_entries: bool = bool(
            getattr(globalConfig, 'ENFORCE_RTH_ENTRIES', True))
        try:
            self.ENTRY_FILL_WAIT_SECONDS = float(getattr(  # pylint: disable=invalid-name
                globalConfig, 'ENTRY_FILL_WAIT_SECONDS',
                self.ENTRY_FILL_WAIT_SECONDS))
        except (TypeError, ValueError):
            pass
        # Most recent order-placement failure, surfaced into the session
        # summary's `errors` so failures are visible in the dashboard instead
        # of only appearing in the log.
        self._last_order_error: Optional[str] = None
        # Portfolio-level kill switch (daily loss / drawdown / manual halt /
        # account status). Gates new entries only, never exits.
        self._risk_guard = RiskGuard(
            globalConfig, lambda: data_provider.get_account_info(),
            lambda **kw: storage.load_session_metadata(**kw))
        # Per-cycle OHLCV cache: avoids redundant API calls when multiple
        # methods (price, RSI, take-profit) need data for the same symbol.
        # Keyed by symbol, cleared at the start of each run cycle.
        self._ohlcv_cache: Dict[str, pd.DataFrame] = {}
        # symbol -> (covered start date, monotonic fetch time) for the cache
        # above. Kept separate because strategies share `_ohlcv_cache` as a
        # plain symbol->DataFrame mapping.
        self._ohlcv_meta: Dict[str, Tuple[datetime, float]] = {}
        # Cancelled entries whose cancel never settled (client_order_id ->
        # watch record). Persisted via storage; loaded lazily on first resolve.
        self._unsettled_entries: Dict[str, Dict[str, Any]] = {}
        self._unsettled_loaded: bool = False
        # Daily exit management (manage_open_positions): ET date being worked,
        # symbols already handled that day, and the last attempt (minutes
        # since the open).
        self._exits_date: Optional[str] = None
        self._exits_handled: set = set()
        self._exits_last_attempt: Optional[float] = None
        # symbol -> position side: opposite-signal exits found while the
        # market was closed, executed after the next open. In memory only: a
        # restart drops them, and the position keeps its stop.
        self._deferred_opposite_exits: Dict[str, str] = {}
        # symbol -> close order id: exits not confirmed filled in time,
        # followed up by manage_open_positions until they fill or die.
        self._exit_orders: Dict[str, str] = {}
        # symbol -> partial sale awaiting its fill (see trim_position).
        self._pending_trims: Dict[str, Dict[str, Any]] = {}

    def set_positions_manager(self, manager: PositionsManager) -> None:
        """Inject a shared PositionsManager instance (single source of state)."""
        self._positions_manager = manager

    def set_dry_run_mode(self, dry_run: bool) -> None:
        """Enable or disable dry run mode, logging only on a change."""
        if self.dry_run == dry_run:
            return
        self.dry_run = dry_run
        if dry_run:
            logger.info(
                "🌵 DRY RUN MODE ENABLED - No actual orders will be placed")
        else:
            logger.info("🚀 LIVE TRADING MODE ENABLED - Orders will be placed")

    def _identify_opportunities(
        self, backtest_results: List[BacktestResult], direction: str
    ) -> List[TradingOpportunity]:
        """Unified, strategy-aware opportunity identification.

        Groups backtest results by ``strategy_name``. Non-RSI registered
        strategies are asked for live signals via their ``evaluate_live_signals``
        hook; the legacy RSI cross logic (engine-native) handles
        ``rsi_mean_reversion`` results. After merging, shared filters apply:
        composite-score sort, alpha/win-rate/trade minimums, existing-position
        dedup, and cross-strategy symbol dedup (highest composite wins).

        Args:
            backtest_results: List of backtest results
            direction: "long" or "short"

        Returns:
            List of trading opportunities sorted by composite_score desc.
        """
        grouped: Dict[str, List[BacktestResult]] = {}
        for result in backtest_results:
            name = getattr(result, "strategy_name", "rsi_mean_reversion")
            grouped.setdefault(name, []).append(result)

        opportunities: List[TradingOpportunity] = []
        for name, results in grouped.items():
            try:
                strategy_cls = get_strategy(name)
            except ValueError:
                strategy_cls = None
                logger.warning(
                    "Backtest results reference unknown strategy '%s' — "
                    "falling back to the legacy RSI opportunity path", name)

            if strategy_cls is not None and strategy_cls.execution_style == "bar_loop":
                # Bar-loop strategies are evaluated by BarLoopEngine on bar
                # close during RTH — the daily session does not trade them.
                logger.debug(
                    "Strategy '%s' is bar_loop — entries managed by BarLoopEngine", name)
                continue

            if strategy_cls is not None and name != "rsi_mean_reversion":
                # Strategy-provided live signals (new framework path).
                try:
                    ctx = StrategyContext(
                        data_provider=data_provider,
                        positions_manager=self._positions_manager,
                        config=globalConfig,
                        as_of=datetime.now(),
                        ohlcv_cache=self._ohlcv_cache,
                        strategy_results=list(results),
                    )
                    signals = strategy_cls().evaluate_live_signals(ctx) or []
                    opportunities.extend(
                        self._signals_to_opportunities(signals, direction, name))
                except Exception as e:  # pylint: disable=broad-exception-caught
                    logger.error(
                        "Error evaluating %s signals for strategy '%s': %s",
                        direction, name, e)
                    continue
            else:
                # Legacy RSI cross path (rsi_mean_reversion + unknown names).
                opportunities.extend(
                    self._rsi_opportunities(results, direction))

        # Shared post-loop filtering
        priority = {
            s: i for i, s in enumerate(
                getattr(globalConfig, "STRATEGIES_ENABLED", None) or [])
        }
        opportunities.sort(key=lambda x: (
            -x.composite_score, priority.get(x.strategy_name, 999)))
        logger.info("🔎 %s entry signals today (RSI cross / strategy signal) "
                    "before quality filters: %d", direction, len(opportunities))
        opportunities = [op for op in opportunities if op.alpha > 0]
        opportunities = [
            op for op in opportunities if op.win_rate >= globalConfig.MIN_WIN_RATE]
        opportunities = [
            op for op in opportunities if op.num_trades >= globalConfig.MIN_NUM_TRADES]
        logger.info("🔎 %s signals after alpha/win-rate/trade-count filters: %d",
                    direction, len(opportunities))

        # Cross-strategy overlap policy: a symbol may only be traded once.
        # The list is already sorted by (composite_score desc, config order),
        # so the first occurrence per symbol wins.
        seen_symbols: set = set()
        deduped: List[TradingOpportunity] = []
        for op in opportunities:
            if op.symbol in seen_symbols:
                continue
            seen_symbols.add(op.symbol)
            deduped.append(op)
        opportunities = deduped

        # Existing-position dedup: exclude only same-direction open positions.
        # Opposite-direction holdings are handled as exits (no flip logic).
        if direction == "long":
            current_symbols = {
                pos.symbol for pos in self._positions_manager.positions
                if not pos.closed and getattr(pos, 'side', 'long') == 'long'}
        else:
            current_symbols = {
                pos.symbol for pos in self._positions_manager.positions
                if not pos.closed and getattr(pos, 'side', 'long') == 'short'}
        opportunities = [
            op for op in opportunities if op.symbol not in current_symbols]

        return opportunities

    def _rsi_opportunities(
        self, backtest_results: List[BacktestResult], direction: str
    ) -> List[TradingOpportunity]:
        """Legacy RSI cross-detection opportunity path (engine-native)."""
        is_long = direction == "long"
        opportunities: List[TradingOpportunity] = []

        for result in backtest_results:
            try:
                # Strategy params (RSI lives in result.params, not on the
                # strategy-agnostic BacktestResult).
                p = result.params or {}
                rsi_period = int(p.get("rsi_period", 14))
                rsi_lower = int(p.get("rsi_lower", 30))
                rsi_upper = int(p.get("rsi_upper", 70))

                # Direction filter
                if not is_long and result.direction != "short":
                    continue

                current_rsi, previous_rsi = self._get_rsi_with_previous(
                    result.symbol, rsi_period)
                if current_rsi is None:
                    continue

                # Cross-detection
                if is_long:
                    is_cross = current_rsi < rsi_lower and (
                        previous_rsi is None or previous_rsi >= rsi_lower
                    )
                else:
                    is_cross = current_rsi > rsi_upper and (
                        previous_rsi is None or previous_rsi <= rsi_upper
                    )

                if previous_rsi is None:
                    logger.debug(
                        "Previous RSI unavailable for %s; using level check as fallback", result.symbol)

                if is_cross:
                    current_price = self._get_current_price(result.symbol)
                    if current_price is None:
                        continue

                    entry_price = round(current_price, 2)
                    if is_long:
                        stop_loss_price = round(
                            entry_price * (1 - globalConfig.STOP_LOSS_PCT), 2)
                        take_profit_price = self._compute_rsi_take_profit(
                            result.symbol, rsi_upper, rsi_period, entry_price)
                    else:
                        stop_loss_price = round(
                            entry_price * (1 + globalConfig.STOP_LOSS_PCT), 2)
                        take_profit_price = self._compute_rsi_cover_price(
                            result.symbol, rsi_lower, rsi_period, entry_price)

                    opportunity = TradingOpportunity(
                        symbol=result.symbol,
                        current_rsi=round(current_rsi, 2),
                        target_rsi_lower=rsi_lower,
                        target_rsi_upper=rsi_upper,
                        rsi_period=rsi_period,
                        backtest_return=round(result.total_return, 2),
                        alpha=round(result.alpha, 2),
                        win_rate=round(result.win_rate, 2),
                        entry_price=entry_price,
                        stop_loss_price=stop_loss_price,
                        take_profit_price=take_profit_price,
                        num_trades=result.num_trades,
                        composite_score=round(result.composite_score, 2),
                        direction="long" if is_long else "short",
                        strategy_name=getattr(
                            result, "strategy_name", "rsi_mean_reversion"),
                    )
                    opportunities.append(opportunity)

            except Exception as e:
                logger.error("Error evaluating %s opportunity for %s: %s",
                             direction, result.symbol, e)
                continue

        return opportunities

    def _signals_to_opportunities(
        self, signals: List[Any], direction: str, strategy_name: str
    ) -> List[TradingOpportunity]:
        """Convert strategy-emitted LiveSignals into TradingOpportunities.

        Strategy-specific fields live in ``signal.extra``; the common fields
        map 1:1 onto TradingOpportunity (RSI-specific fields are zeroed for
        non-RSI strategies).
        """
        opportunities: List[TradingOpportunity] = []
        for sig in signals:
            try:
                if getattr(sig, "direction", "long") != direction:
                    continue
                entry_price = getattr(sig, "entry_price", None)
                if entry_price is None:
                    logger.debug(
                        "Signal for %s has no entry price — skipping", sig.symbol)
                    continue
                opportunities.append(TradingOpportunity(
                    symbol=sig.symbol,
                    backtest_return=round(
                        getattr(sig, "backtest_return", 0.0), 2),
                    alpha=round(getattr(sig, "alpha", 0.0), 2),
                    win_rate=round(getattr(sig, "win_rate", 0.0), 2),
                    entry_price=round(float(entry_price), 2),
                    stop_loss_price=(
                        round(float(sig.stop_loss), 2)
                        if getattr(sig, "stop_loss", None) is not None else None),
                    take_profit_price=(
                        round(float(sig.take_profit), 2)
                        if getattr(sig, "take_profit", None) is not None else None),
                    num_trades=int(getattr(sig, "num_trades", 0)),
                    composite_score=round(
                        getattr(sig, "composite_score", 0.0), 2),
                    direction=direction,
                    strategy_name=strategy_name,
                    intraday=_strategy_is_bar_loop(strategy_name),
                ))
            except Exception as e:  # pylint: disable=broad-exception-caught
                logger.error(
                    "Error converting %s signal for strategy '%s': %s",
                    direction, strategy_name, e)
                continue
        return opportunities

    def identify_buying_opportunities(self, backtest_results: List[BacktestResult]) -> List[TradingOpportunity]:
        """Identify current buying opportunities based on backtest results."""
        return self._identify_opportunities(backtest_results, "long")

    def identify_shorting_opportunities(self, backtest_results: List[BacktestResult]) -> List[TradingOpportunity]:
        """Identify current short-selling opportunities based on backtest results."""
        return self._identify_opportunities(backtest_results, "short")

    def _strategy_budgets(self, equity: float) -> Dict[str, float]:
        """Per-strategy notional caps (see ``sizing.strategy_budgets``)."""
        enabled = list(getattr(globalConfig, "STRATEGIES_ENABLED", None)
                       or ["rsi_mean_reversion"])
        # Configured weights, reduced by the weekly evaluation in active mode.
        allocation = current_weights(storage, globalConfig)
        return strategy_budgets(equity, enabled, allocation)

    def _exposure_multiplier(self) -> float:
        """Drawdown-based size multiplier from the risk guard, in [0, 1]."""
        value = self._risk_guard.exposure_multiplier()
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return 1.0
        return min(max(float(value), 0.0), 1.0)

    def _exposure_is_known(self) -> bool:
        """False when the multiplier is a fallback for missing data."""
        return getattr(self._risk_guard, 'exposure_known', True) is not False

    def _sizing_policy(self) -> SizingPolicy:
        """Position-size limits from config (optional ones default to off)."""
        def pct(name: str) -> float:
            value = getattr(globalConfig, name, 0.0)
            return float(value) if isinstance(value, (int, float)) else 0.0
        return SizingPolicy(
            size_pct=globalConfig.POSITION_SIZE_PCT,
            risk_per_trade_pct=pct('RISK_PER_TRADE_PCT'),
            vol_target_pct=pct('POSITION_VOL_TARGET_PCT'),
            exposure=self._exposure_multiplier())

    def _sizing_candidates(self, opportunities: List[TradingOpportunity],
                           policy: SizingPolicy) -> List[Candidate]:
        """Opportunities as sizing input; volatility only when it is used."""
        def volatility(symbol: str) -> Optional[float]:
            if policy.vol_target_pct <= 0:
                return None
            bars = self._fetch_ohlcv_once(symbol, self.VOL_LOOKBACK_DAYS)
            vol = (annualized_volatility(bars['close'])
                   if not bars.empty and 'close' in bars else None)
            if vol is None:
                logger.warning("No volatility estimate for %s — sized without "
                               "the volatility cap", symbol)
            return vol
        return [Candidate(
            item=op, symbol=op.symbol, strategy=op.strategy_name,
            price=op.entry_price, stop_price=op.stop_loss_price,
            annual_vol=volatility(op.symbol)) for op in opportunities]

    def _strategy_notional_used(self) -> Dict[str, float]:
        """Notional currently deployed per strategy (open positions only)."""
        used: Dict[str, float] = {}
        for pos in (self._positions_manager.positions or []):
            if getattr(pos, "closed", False):
                continue
            name = getattr(pos, "strategy_name", "rsi_mean_reversion")
            used[name] = used.get(name, 0.0) + \
                pos.entry_price * abs(pos.quantity)
        return used

    def _new_positions_remaining_today(self) -> int:
        """New-position allowance left today (US/Eastern), longs + shorts.

        Counts every position opened today (open or closed, either direction —
        this includes entries placed earlier in the same session) against
        MAX_NEW_POSITIONS_PER_DAY, so re-runs, queue flushes and the bar loop
        do not each get a fresh allowance.
        """
        today = datetime.now(US_EASTERN).date()
        opened_today = 0
        for pos in self._positions_manager.positions:
            entry = getattr(pos, 'entry_date', None)
            if entry is None:
                continue
            if _strategy_is_portfolio(getattr(pos, 'strategy_name', None)):
                continue
            try:
                if ensure_utc(entry).astimezone(US_EASTERN).date() == today:
                    opened_today += 1
            except (TypeError, ValueError, AttributeError):
                continue
        return max(0, globalConfig.MAX_NEW_POSITIONS_PER_DAY - opened_today)

    def calculate_position_sizes(self, opportunities: List[TradingOpportunity]) -> List[Tuple[TradingOpportunity, int]]:
        """
        Calculate position sizes for trading opportunities.

        Args:
            opportunities: List of trading opportunities

        Returns:
            List of(opportunity, shares) tuples
        """
        try:
            account_info = data_provider.get_account_info()
            current_positions = [
                pos for pos in self._positions_manager.positions if not pos.closed]

            if not account_info:
                logger.warning(
                    "Account info not available - cannot calculate position sizes")
                return []

            cash = account_info['cash']
            equity = account_info['equity']
            buying_power = account_info.get('buying_power', 0)
            logger.info(
                "Cash available: $%.2f, Equity: $%.2f, Buying Power: $%.2f", cash, equity, buying_power)

            # Check if we have enough buying power to trade
            if buying_power <= 0:
                logger.info("Insufficient buying power available")
                return []

            # Calculate how many new positions we can take (portfolio-strategy
            # positions have their own budget and slot count).
            current_position_count = sum(
                1 for p in current_positions
                if not _strategy_is_portfolio(getattr(p, 'strategy_name', None)))
            max_new_positions = min(
                self._new_positions_remaining_today(),
                globalConfig.MAX_POSITIONS - current_position_count
            )

            if max_new_positions <= 0:
                logger.info("No new positions allowed")
                return []

            # Per-strategy capital budgets (Phase C multi-strategy allocation).
            budgets = self._strategy_budgets(equity)
            strategy_used = self._strategy_notional_used()

            # Cash guard: never commit more than the cash actually available
            # after reserving the configured minimum cash buffer. Without this
            # sizing was driven purely by equity (POSITION_SIZE_PCT), so a run
            # could attempt orders exceeding available cash — and `cash` was
            # only ever logged, never used.
            min_cash_pct = getattr(globalConfig, 'MIN_CASH_PCT', 0.0) or 0.0
            investable_cash = max(0.0, cash - equity * min_cash_pct)
            if investable_cash <= 0:
                logger.info(
                    "No investable cash available (cash=$%.2f, min buffer $%.2f)",
                    cash, equity * min_cash_pct)
                return []

            policy = self._sizing_policy()
            return allocate_entries(
                self._sizing_candidates(opportunities, policy), policy,
                equity=equity, capital=investable_cash,
                max_new=max_new_positions, budgets=budgets, used=strategy_used)

        except Exception as e:
            logger.error("Error calculating position sizes: %s", e)
            return []

    def calculate_short_position_sizes(self, opportunities: List[TradingOpportunity]) -> List[Tuple[TradingOpportunity, int]]:
        """
        Calculate position sizes for short-selling opportunities.

        Enforces max_short_long_ratio: current + new short notional must not exceed
        equity * MAX_SHORT_LONG_RATIO.

        Args:
            opportunities: List of short trading opportunities

        Returns:
            List of (opportunity, shares) tuples
        """
        try:
            account_info = data_provider.get_account_info()
            current_positions = [
                pos for pos in self._positions_manager.positions if not pos.closed]

            if not account_info:
                logger.warning(
                    "Account info not available - cannot calculate short position sizes")
                return []

            equity = account_info['equity']
            buying_power = account_info.get('buying_power', 0) or 0

            if buying_power <= 0:
                logger.info("Insufficient buying power for new shorts")
                return []

            # Calculate total notional value of existing short positions.
            # quantity is negative for shorts, so use abs() — otherwise the
            # cap is INCREASED by the existing short size instead of reduced.
            current_short_notional = sum(
                pos.entry_price * abs(pos.quantity)
                for pos in current_positions
                if getattr(pos, 'side', 'long') == 'short'
            )

            max_short_notional = equity * globalConfig.MAX_SHORT_LONG_RATIO
            available_short_notional = max_short_notional - current_short_notional
            # Cap by buying power, keeping the MIN_CASH_PCT buffer free.
            min_cash_pct = getattr(globalConfig, 'MIN_CASH_PCT', 0.0) or 0.0
            available_short_notional = min(
                available_short_notional,
                buying_power - equity * min_cash_pct)

            logger.info(
                "Short leverage: existing=%d, notional=$%.2f, max=$%.2f, available=$%.2f",
                sum(1 for p in current_positions if getattr(
                    p, 'side', 'long') == 'short'),
                current_short_notional, max_short_notional, available_short_notional
            )

            if available_short_notional <= 0:
                logger.info(
                    "Short notional cap reached — no additional shorts allowed")
                return []

            # Calculate how many new short positions we can take
            current_position_count = sum(
                1 for p in current_positions
                if not _strategy_is_portfolio(getattr(p, 'strategy_name', None)))
            max_new_positions = min(
                self._new_positions_remaining_today(),
                globalConfig.MAX_POSITIONS - current_position_count
            )

            if max_new_positions <= 0:
                logger.info("No new short positions allowed (position cap)")
                return []

            if not opportunities:
                return []

            # Per-strategy capital budgets (same rule as longs); the remaining
            # short capacity is split evenly over the slots that can be filled.
            policy = self._sizing_policy()
            return allocate_entries(
                self._sizing_candidates(opportunities, policy), policy,
                equity=equity, capital=available_short_notional,
                max_new=max_new_positions,
                budgets=self._strategy_budgets(equity),
                used=self._strategy_notional_used(),
                per_position_cap=(available_short_notional
                                  / min(len(opportunities), max_new_positions)))

        except Exception as e:
            logger.error("Error calculating short position sizes: %s", e)
            return []

    def _place_order(self, opportunity: TradingOpportunity, shares: int, side: OrderSide, quantity_sign: int,
                     label: str, profit_label: str) -> bool:
        """Unified order placement for long (buy) and short (sell) orders.

        Args:
            opportunity: Trading opportunity
            shares: Number of shares
            side: OrderSide.BUY or OrderSide.SELL
            quantity_sign: 1 for long, -1 for short
            label: Human-readable label (e.g. "buy", "SHORT")
            profit_label: Human-readable profit label (e.g. "Take profit", "Cover target")

        Returns:
            True if order was placed successfully
        """
        order_success = False
        client_order_id: Optional[str] = None
        placed_order_id: Optional[str] = None
        entry_fill_price: Optional[float] = None
        # Actual filled quantity (None until a fill is confirmed). The recorded
        # Position/Order qty always uses this when known, never `shares`.
        entry_filled_qty: Optional[float] = None
        # Ledger status for the entry order: 'filled' for a confirmed full
        # fill, 'canceled' when only part filled before the cancel settled.
        entry_ledger_status = "filled"
        self._last_order_error = None
        try:
            if self.dry_run:
                logger.info("🔍 DRY RUN: Would place %s order for %d shares of %s at $%.2f",
                            label, shares, opportunity.symbol, opportunity.entry_price)
                logger.info("🔍 DRY RUN: Stop loss: %s, %s: %s",
                            _fmt_price(opportunity.stop_loss_price), profit_label,
                            _fmt_price(opportunity.take_profit_price))
                logger.info("🔍 DRY RUN: Position value: $%.2f",
                            shares * opportunity.entry_price)
                return True
            else:
                if getattr(self._positions_manager, 'reconcile_ok', True) is False:
                    logger.error(
                        "Refusing %s entry for %s: last broker positions "
                        "reconcile FAILED (open set unknown)",
                        label, opportunity.symbol)
                    self._last_order_error = (
                        "broker positions unavailable — entry refused")
                    return False
                if self.trading_client is None:
                    logger.error(
                        "Trading client not available - cannot place order")
                    self._last_order_error = (
                        f"trading client unavailable — could not place "
                        f"{label} order for {opportunity.symbol}")
                    return False

                # RTH guard: refuse to submit entries outside regular trading
                # hours. Off-hours market/bracket orders queue at the broker
                # and cannot fill within the confirmation window, which is what
                # produced positions recorded at estimated prices. (Queueing
                # the signal for the next open is a later step.)
                if self.enforce_rth_entries and not is_regular_trading_hours():
                    logger.warning(
                        "Skipping %s entry for %s — outside regular trading "
                        "hours (RTH 09:30–16:00 ET). Signal not submitted.",
                        label, opportunity.symbol)
                    self._last_order_error = (
                        f"{opportunity.symbol}: entry skipped — outside RTH")
                    return False

                if self._has_unsettled_entry(opportunity.symbol):
                    self._last_order_error = (
                        f"{opportunity.symbol}: entry skipped — an earlier "
                        "entry order is still unsettled")
                    logger.warning(self._last_order_error)
                    return False

                # No new positions while storage is down: an entry we cannot
                # record loses its metadata (stop/target, RSI params) and a
                # restart would adopt it as 'unattributed'.  Exits still run.
                if not _storage_available():
                    logger.error(
                        "Refusing %s entry for %s: storage (database) is "
                        "unavailable", label, opportunity.symbol)
                    self._last_order_error = (
                        f"{opportunity.symbol}: entry blocked — database "
                        "unavailable")
                    return False

                # Portfolio kill switch: blocks NEW entries only.
                risk_reason = self._risk_guard.entry_block_reason()
                if risk_reason:
                    self._last_order_error = (
                        f"{opportunity.symbol}: entry blocked — {risk_reason}")
                    return False

                client_order_id = self._make_unique_client_order_id(
                    generate_client_order_id(
                        opportunity.symbol,
                        "BUY" if side == OrderSide.BUY else "SELL",
                        datetime.now(),
                        strategy=opportunity.strategy_name,
                    )
                )

                # Simple market entry — protection is armed only after the
                # fill is confirmed (below), so an unfilled/queued entry never
                # leaves orphan bracket legs at the broker.
                order_request = MarketOrderRequest(
                    symbol=opportunity.symbol,
                    qty=shares,
                    side=side,
                    time_in_force=TimeInForce.DAY,
                    client_order_id=client_order_id,
                )

                order = self._submit_order(order_request)
                # Alpaca returns a uuid.UUID; keep ids as str everywhere (a
                # UUID object made every position_metadata write fail).
                raw_order_id = getattr(order, 'id', None)
                placed_order_id = (str(raw_order_id)
                                   if raw_order_id is not None else None)
                logger.info("Order placed successfully: %s", placed_order_id)
                logger.info("%s order for %d shares of %s at $%.2f",
                            label.title(), shares, opportunity.symbol, opportunity.entry_price)
                logger.info("Stop loss: %s, %s: %s",
                            _fmt_price(opportunity.stop_loss_price), profit_label,
                            _fmt_price(opportunity.take_profit_price))

                order_success = True

                # Confirm the fill before assuming a position exists. A market
                # order during RTH fills almost immediately; a queued/held
                # order is cancelled so it cannot fill later.
                entry_fill_price, filled_qty, entry_status = \
                    self._wait_for_entry_fill(
                        placed_order_id, timeout=self.ENTRY_FILL_WAIT_SECONDS)

                if entry_status in {'rejected', 'canceled', 'cancelled',
                                    'expired', 'suspended'}:
                    logger.error(
                        "Entry order %s for %s reached terminal status '%s' — "
                        "no position recorded", placed_order_id,
                        opportunity.symbol, entry_status)
                    self._save_unfilled_entry_order(
                        opportunity, placed_order_id, client_order_id, side,
                        shares, entry_status)
                    order_success = False
                elif entry_fill_price is None:
                    logger.warning(
                        "Could not confirm entry fill for %s (status=%s) — "
                        "cancelling the entry", opportunity.symbol,
                        entry_status)
                    self._cancel_entry_order(placed_order_id)
                    # The order may be 'pending_cancel' and still fill — wait
                    # (bounded) for a terminal status before re-querying.
                    settled = self._wait_for_orders_cancelled(
                        [str(placed_order_id)],
                        timeout=self._entry_cancel_settle_seconds(),
                        unreadable_ok=False)
                    entry_fill_price, entry_filled_qty = \
                        self._requery_entry_fill(placed_order_id)
                    if not settled:
                        logger.error(
                            "Entry order %s for %s did not reach a terminal "
                            "status after cancel — it may still fill. NOT "
                            "recording a position now; added to the "
                            "unsettled-entry watch list (resolved on the next "
                            "tick; reconcile also adopts any real position).", placed_order_id, opportunity.symbol)
                        self._register_unsettled_entry(
                            opportunity, placed_order_id, client_order_id,
                            shares, side, quantity_sign, label)
                        entry_fill_price, entry_filled_qty = None, None
                        order_success = False
                    elif entry_fill_price is None or not entry_filled_qty:
                        logger.error(
                            "Entry order %s for %s unfilled after cancel "
                            "(status=%s) — no position recorded",
                            placed_order_id, opportunity.symbol, entry_status)
                        self._save_unfilled_entry_order(
                            opportunity, placed_order_id, client_order_id,
                            side, shares, "canceled")
                        entry_fill_price, entry_filled_qty = None, None
                        order_success = False
                    else:
                        entry_ledger_status = "canceled"
                        logger.warning(
                            "Entry %s for %s filled %.0f of %d shares @ $%.2f "
                            "before cancel settled — recording the filled part",
                            placed_order_id, opportunity.symbol,
                            entry_filled_qty, shares, entry_fill_price)
                else:
                    entry_filled_qty = (
                        float(filled_qty) if filled_qty else float(shares))
                    logger.info(
                        "Confirmed entry fill for %s: %d shares @ $%.2f "
                        "(estimated $%.2f)", opportunity.symbol,
                        entry_filled_qty, entry_fill_price,
                        opportunity.entry_price)

                # Arm protection only against actually-filled shares.
                if order_success and entry_fill_price is not None:
                    self._arm_entry_protection(
                        opportunity, float(entry_filled_qty), quantity_sign)

        except Exception as e:
            error_msg = "Error placing %s order for %s: %s" % (
                label, opportunity.symbol, e)
            if self.dry_run:
                error_msg = "🔍 DRY RUN: " + error_msg
            logger.error(error_msg)
            self._last_order_error = error_msg

        if order_success and entry_fill_price is None:
            # An exception after submission (before the fill was confirmed)
            # must not fall through to recording a position at the estimated
            # price — that is the phantom-position path. Reconcile adopts any
            # real broker position on the next cycle.
            logger.error(
                "Entry for %s submitted but fill not confirmed — no position "
                "recorded; reconcile will adopt it if it filled",
                opportunity.symbol)
            order_success = False

        if order_success:
            recorded_entry_price = (
                entry_fill_price if entry_fill_price is not None
                else opportunity.entry_price)
            recorded_qty = (
                entry_filled_qty if entry_filled_qty else float(shares))
            self._record_entry_position(
                opportunity, order_id=placed_order_id,
                client_order_id=client_order_id, side=side,
                quantity_sign=quantity_sign, filled_qty=recorded_qty,
                fill_price=recorded_entry_price,
                ledger_status=entry_ledger_status)
        elif not self.dry_run:
            logger.warning(
                "Order for %s did not succeed — position NOT added to manager", opportunity.symbol)

        return order_success

    def _entry_cancel_settle_seconds(self) -> float:
        """Configured max wait for a cancelled entry to settle."""
        try:
            return float(getattr(globalConfig, 'ENTRY_CANCEL_SETTLE_SECONDS',
                                 self.ENTRY_CANCEL_SETTLE_SECONDS))
        except (TypeError, ValueError):
            return float(self.ENTRY_CANCEL_SETTLE_SECONDS)

    def _arm_entry_protection(self, opportunity: TradingOpportunity,
                              filled_qty: float, quantity_sign: int) -> bool:
        """Arm the protective OCO for actually-filled entry shares.

        Entries with neither a stop nor a target (portfolio strategies) get no
        protective order by design.
        """
        if (opportunity.stop_loss_price is None
                and opportunity.take_profit_price is None):
            return True
        protected = self.place_oco_close_order(
            opportunity.symbol,
            float(filled_qty),
            opportunity.stop_loss_price,
            opportunity.take_profit_price,
            side="short" if quantity_sign < 0 else "long")
        if not protected:
            logger.error(
                "Entry filled for %s but protective OCO could not "
                "be placed — position is UNPROTECTED until the next "
                "reconcile re-arms it.", opportunity.symbol)
        return bool(protected)

    def _record_entry_position(
            self, opportunity: TradingOpportunity, *,
            order_id: Optional[str], client_order_id: Optional[str],
            side: OrderSide, quantity_sign: int, filled_qty: float,
            fill_price: float, entry_date: Optional[datetime] = None,
            ledger_status: str = "new", adopt_existing: bool = False) -> None:
        """Record a filled entry as a Position and persist it to the ledger.

        With ``adopt_existing`` an already-open position for the symbol (e.g.
        adopted by reconcile as an untagged rsi position) is updated in place
        (strategy, SL/TP, order ids) instead of opening a second one.
        """
        entry_ts = entry_date or utc_now()
        try:
            existing = (self._find_open_position(opportunity.symbol)
                        if adopt_existing or opportunity.add_to_existing
                        else None)
            if existing is not None and opportunity.add_to_existing:
                # The position keeps its entry order, date and strategy; the
                # broker supplies the new quantity and average price.
                self._positions_manager.invalidate_reconciliation_cache()
            elif existing is not None:
                existing.strategy_name = opportunity.strategy_name
                existing.stop_loss_price = opportunity.stop_loss_price
                existing.take_profit_price = opportunity.take_profit_price
                existing.client_order_id = client_order_id
                existing.order_id = order_id
                existing.intraday = opportunity.intraday
                existing.alpha = opportunity.alpha
                existing.rsi_period = opportunity.rsi_period
                existing.rsi_lower = opportunity.target_rsi_lower
                existing.rsi_upper = opportunity.target_rsi_upper
                logger.info(
                    "Updated existing %s position (adopted by reconcile) "
                    "with strategy=%s SL/TP from the watched entry",
                    opportunity.symbol, opportunity.strategy_name)
                self._positions_manager.persist_positions()
            else:
                new_position = Position(
                    symbol=opportunity.symbol,
                    quantity=filled_qty * quantity_sign,
                    entry_price=fill_price,
                    current_price=fill_price,
                    current_rsi=opportunity.current_rsi,
                    entry_date=entry_ts,
                    alpha=opportunity.alpha,
                    rsi_period=opportunity.rsi_period,
                    rsi_lower=opportunity.target_rsi_lower,
                    rsi_upper=opportunity.target_rsi_upper,
                    stop_loss_price=opportunity.stop_loss_price,
                    take_profit_price=opportunity.take_profit_price,
                    closed=False,
                    exit_date=None,
                    order_id=order_id,
                    client_order_id=client_order_id,
                    strategy_name=opportunity.strategy_name,
                    intraday=opportunity.intraday,
                    composite_score=getattr(
                        opportunity, 'composite_score', 0.0) or 0.0,
                )
                self._positions_manager.open_position(new_position)
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.error("Error adding position to positions manager for %s: %s",
                         opportunity.symbol, e)

        # Persist the order to the ledger (idempotent via client_order_id).
        try:
            if client_order_id:
                storage.save_orders([
                    Order(
                        client_order_id=client_order_id,
                        order_id=order_id,
                        symbol=opportunity.symbol,
                        side="buy" if side == OrderSide.BUY else "sell",
                        qty=filled_qty,
                        order_type="market",
                        order_class="simple",
                        status=ledger_status,
                        stop_price=opportunity.stop_loss_price,
                        limit_price=opportunity.take_profit_price,
                        submitted_at=entry_ts,
                        filled_at=(entry_ts if ledger_status in
                                   ("filled", "canceled") else None),
                        leg="entry",
                    )
                ])
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.error("Error saving order to storage for %s: %s",
                         opportunity.symbol, e)

    def _save_unfilled_entry_order(
            self, opportunity: TradingOpportunity, order_id: Optional[str],
            client_order_id: Optional[str], side: OrderSide, shares: float,
            status: Optional[str]) -> None:
        """Record an entry that never filled in the order ledger.

        Without this, entries cancelled unfilled at the open left no trace in
        the ledger (e.g. every momentum_rank buy on 2026-11-16 and 11-23).
        """
        if not client_order_id:
            return
        try:
            storage.save_orders([
                Order(
                    client_order_id=client_order_id,
                    order_id=order_id,
                    symbol=opportunity.symbol,
                    side="buy" if side == OrderSide.BUY else "sell",
                    qty=float(shares),
                    order_type="market",
                    order_class="simple",
                    status=str(status or "canceled"),
                    stop_price=opportunity.stop_loss_price,
                    limit_price=opportunity.take_profit_price,
                    submitted_at=utc_now(),
                    filled_at=None,
                    leg="entry",
                )
            ])
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.error("Error saving unfilled entry order for %s: %s",
                         opportunity.symbol, e)

    # -- unsettled-entry watch list ------------------------------------------

    def _register_unsettled_entry(
            self, opportunity: TradingOpportunity, order_id: Optional[str],
            client_order_id: Optional[str], shares: int, side: OrderSide,
            quantity_sign: int, label: str) -> None:
        """Watch a cancelled entry whose cancel has not settled; persist it."""
        key = client_order_id or str(order_id)
        self._unsettled_entries[key] = {
            'client_order_id': client_order_id or key,
            'order_id': str(order_id) if order_id else None,
            'symbol': opportunity.symbol,
            'shares': shares,
            'side': 'buy' if side == OrderSide.BUY else 'sell',
            'quantity_sign': quantity_sign,
            'label': label,
            'opportunity': asdict(opportunity),
            'first_seen': utc_now().isoformat(),
        }
        try:
            storage.save_unsettled_entries([self._unsettled_entries[key]])
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.error("Could not persist unsettled entry %s: %s", key, e)

    def _has_unsettled_entry(self, symbol: str) -> bool:
        """True while a cancelled entry for ``symbol`` may still fill."""
        return any(rec.get('symbol') == symbol
                   for rec in self._unsettled_entries.values())

    def _load_unsettled_entries_once(self) -> None:
        """Load persisted watch records (after a restart) exactly once."""
        if self._unsettled_loaded:
            return
        self._unsettled_loaded = True
        try:
            rows = storage.load_unsettled_entries()
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.error("Could not load unsettled entries: %s", e)
            return
        if not isinstance(rows, list):
            return
        for row in rows:
            if isinstance(row, dict) and row.get('client_order_id'):
                self._unsettled_entries.setdefault(
                    row['client_order_id'], row)

    def _drop_unsettled_entry(self, key: str) -> None:
        self._unsettled_entries.pop(key, None)
        try:
            storage.delete_unsettled_entries([key])
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.error("Could not delete unsettled entry %s: %s", key, e)

    def resolve_unsettled_entries(self) -> Dict[str, int]:
        """Resolve cancelled-but-unsettled entry orders on the watch list.

        Terminal + filled: record the position (or update one reconcile already
        adopted) and arm the OCO. Terminal + unfilled: drop. Still not terminal
        after UNSETTLED_ENTRY_MAX_AGE_SECONDS: ERROR, re-attempt the cancel and
        keep watching. No-op in dry-run.
        """
        summary = {'resolved': 0, 'filled': 0, 'pending': 0}
        if self.dry_run or self.trading_client is None:
            return summary
        self.settle_trims()
        self._load_unsettled_entries_once()
        for key, rec in list(self._unsettled_entries.items()):
            try:
                outcome = self._resolve_one_unsettled(key, rec)
            except Exception as e:  # pylint: disable=broad-exception-caught
                logger.error("Error resolving unsettled entry %s: %s", key, e)
                outcome = 'pending'
            if outcome == 'pending':
                summary['pending'] += 1
            else:
                summary['resolved'] += 1
                if outcome == 'filled':
                    summary['filled'] += 1
        return summary

    def _resolve_one_unsettled(self, key: str, rec: Dict[str, Any]) -> str:
        """Return 'pending', 'filled' or 'unfilled' for one watch record."""
        order_id = rec.get('order_id')
        symbol = rec.get('symbol')
        try:
            order = self.trading_client.get_order_by_id(order_id)
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.warning("Could not poll unsettled entry %s (%s): %s",
                           order_id, symbol, e)
            return 'pending'

        status = _status_str(getattr(order, 'status', None))
        if status not in _TERMINAL_ORDER_STATUSES:
            first_seen = _parse_queued_at(rec.get('first_seen'))
            age = ((utc_now() - first_seen).total_seconds()
                   if first_seen else 0.0)
            if age > self.UNSETTLED_ENTRY_MAX_AGE_SECONDS:
                logger.error(
                    "Unsettled entry %s for %s still '%s' after %.0f min — "
                    "re-attempting cancel; position may be UNPROTECTED",
                    order_id, symbol, status, age / 60)
                self._cancel_entry_order(order_id)
            return 'pending'

        try:
            filled_qty = float(getattr(order, 'filled_qty', None) or 0)
        except (TypeError, ValueError):
            filled_qty = 0.0
        if filled_qty <= 0:
            logger.info("Unsettled entry %s for %s ended '%s' unfilled — "
                        "dropping from watch list", order_id, symbol, status)
            self._drop_unsettled_entry(key)
            return 'unfilled'

        opp_data = rec.get('opportunity') or {}
        opportunity = TradingOpportunity(**{
            k: v for k, v in opp_data.items() if k in _OPPORTUNITY_FIELDS})
        price_raw = getattr(order, 'filled_avg_price', None)
        try:
            fill_price = float(price_raw)
        except (TypeError, ValueError):
            fill_price = float(opportunity.entry_price)
            logger.warning(
                "Unsettled entry %s for %s has no fill price — using the "
                "estimated entry price $%.2f", order_id, symbol, fill_price)
        filled_at = getattr(order, 'filled_at', None)
        entry_date = (ensure_utc(filled_at)
                      if isinstance(filled_at, datetime) else None)
        quantity_sign = int(rec.get('quantity_sign') or 1)
        side = OrderSide.BUY if rec.get('side') == 'buy' else OrderSide.SELL

        adopted = self._find_open_position(symbol) is not None
        logger.warning(
            "Unsettled entry %s for %s resolved '%s': filled %.0f @ $%.2f%s",
            order_id, symbol, status, filled_qty, fill_price,
            " (position already adopted by reconcile)" if adopted else "")
        self._record_entry_position(
            opportunity, order_id=order_id,
            client_order_id=rec.get('client_order_id'), side=side,
            quantity_sign=quantity_sign, filled_qty=filled_qty,
            fill_price=fill_price, entry_date=entry_date,
            ledger_status="filled", adopt_existing=True)
        if not adopted or not self._get_active_orders_for_symbol(symbol):
            self._arm_entry_protection(opportunity, filled_qty, quantity_sign)
        self._drop_unsettled_entry(key)
        return 'filled'

    def place_buy_order(self, opportunity: TradingOpportunity, shares: int) -> bool:
        """Place a buy order for a trading opportunity."""
        return self._place_order(opportunity, shares, OrderSide.BUY, 1, "buy", "Take profit")

    def place_short_order(self, opportunity: TradingOpportunity, shares: int) -> bool:
        """Place a short-sell order for a trading opportunity."""
        return self._place_order(opportunity, shares, OrderSide.SELL, -1, "SHORT", "Cover target")

    def _is_shortable(self, symbol: str) -> bool:
        """Whether ``symbol`` may be shorted, per the broker's asset metadata.

        Unknown metadata is treated as shortable so a lookup hiccup never
        disables short selling; an explicit ``shortable=False`` is respected,
        since attempting it is a guaranteed rejection
        (``42210000 asset cannot be sold short``).
        """
        try:
            shortable = data_provider.get_asset_shortable(symbol)
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.debug("Shortability lookup failed for %s: %s", symbol, e)
            return True
        return shortable is not False

    def _find_open_position(self, symbol: str) -> Optional[Position]:
        """Return the open position for a symbol, or None."""
        return next(
            (pos for pos in self._positions_manager.positions
             if pos.symbol == symbol and not pos.closed),
            None
        )

    def _has_opposite_position(self, symbol: str, direction: str) -> bool:
        """True if there is an open position in the opposite direction."""
        existing = self._find_open_position(symbol)
        if existing is None:
            return False
        return getattr(existing, 'side', 'long') != direction

    def _exit_opposite_position(self, symbol: str, new_direction: str) -> bool:
        """
        Exit an open position held in the opposite direction of ``new_direction``.

        Replaces the old flip logic: when a signal fires in the opposite
        direction of an existing position, we close that position instead of
        opening a new opposite position.

        Args:
            symbol: Stock symbol
            new_direction: The direction we are considering ("long" or "short")

        Returns:
            True if an opposite position was closed; False if there was none
            or the close failed.
        """
        existing = self._find_open_position(symbol)
        if existing is None:
            return False

        existing_side = getattr(existing, 'side', 'long')
        if existing_side == new_direction:
            return False  # Same direction — nothing to exit

        logger.info(
            "🔄 Exiting %s: closing existing %s position (signal in opposite direction)",
            symbol, existing_side
        )

        if self._market_closed_for_exits():
            # The stop's cancel would not settle until the open, so the exit
            # would be rejected and the position left without a stop.
            logger.info(
                "Market closed — %s exit deferred to the next open; its stop "
                "stays in place", symbol)
            self._deferred_opposite_exits[symbol] = existing_side
            return False

        # A live stop/take-profit reserves the shares; free them first.
        self._release_shares_for_exit(symbol, abs(existing.quantity))

        # Use the side-aware market close so the exit is persisted to the
        # order ledger, records the real fill price, and only marks the
        # position closed when the broker close succeeds.
        if self.close_position_at_market(existing, "opposite_signal"):
            return True

        logger.error("Failed to exit opposite position for %s", symbol)
        self._restore_protection(existing)
        return False

    # -- position exit helpers ----------------------------------------------

    @staticmethod
    def _is_stop_breached(side: str, stop_loss_price: Any,
                          current_price: Any) -> bool:
        """True when a protective stop is already at/through the market price.

        Stops are anchored to the *entry* price, so a position that has moved
        further than ``STOP_LOSS_PCT`` against us produces a stop that has
        already been triggered.  Alpaca will not hold such a level as an OCO
        leg — it cancels the sibling take-profit leg and leaves a standalone
        stop — so the position keeps running past its risk limit instead of
        exiting.  Such positions must be closed at market instead.

        Non-numeric/unknown prices return False (treated as "not breached") so
        a missing quote never triggers an unintended liquidation.
        """
        if stop_loss_price is None or current_price is None:
            return False
        try:
            stop = float(stop_loss_price)
            current = float(current_price)
        except (TypeError, ValueError):
            return False

        if side == "short":
            # A short's stop sits ABOVE entry; it is breached once the market
            # rises to (or past) it.
            return current >= stop
        # A long's stop sits BELOW entry; it is breached once the market
        # falls to (or past) it.
        return current <= stop

    def _market_closed_for_exits(self) -> bool:
        """True when protective orders must be left alone (market closed).

        Outside regular hours a cancel is accepted but only settles at the
        open: the shares stay reserved, the exit or replacement is rejected,
        and the position ends up with no stop at all.
        """
        return (self.enforce_rth_entries and not self.dry_run
                and not is_regular_trading_hours())

    def _restore_protection(self, position: Position) -> bool:
        """Re-place a position's stored stop/take-profit after a failed exit."""
        stop = getattr(position, 'stop_loss_price', None)
        take = getattr(position, 'take_profit_price', None)
        if self.dry_run or not stop or not take:
            return False
        restored = self.place_oco_close_order(
            position.symbol, abs(position.quantity), stop, take,
            side=getattr(position, 'side', 'long'))
        if not restored:
            logger.error(
                "🚨 %s may have NO stop: the exit failed and its protective "
                "order could not be restored", position.symbol)
        return restored

    def _release_shares_for_exit(self, symbol: str, shares: float) -> bool:
        """Free a position's shares so a market exit can be submitted.

        A live stop/TP order reserves the shares, so a market close is rejected
        with 40310000 until those orders are cancelled.  Unlike an OCO
        *refresh* (which must keep protection when it cannot replace it), an
        exit is terminal — cancelling the protective orders is the correct
        move, and the position is about to be flat anyway.
        """
        if self.dry_run:
            return True

        try:
            blocking = self._get_active_orders_for_symbol(symbol)
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.warning(
                "Could not list orders blocking exit of %s: %s", symbol, e)
            return True

        if not blocking:
            return True  # nothing reserved — the shares are already free

        cancelled = self._cancel_open_orders_for_symbol(symbol)
        if cancelled and not self._wait_for_orders_cancelled(cancelled):
            logger.warning(
                "Cancel of %s for %s did not settle in time — attempting the "
                "exit anyway", cancelled, symbol)
        self._wait_for_position_qty_available(symbol, abs(float(shares)))
        return True

    def _force_close_position(self, session_summary: Dict[str, Any],
                              position: Position, reason: str) -> bool:
        """Exit ``position`` at market, recording the exit ``reason``.

        Shared by the max-hold-day and breached-stop paths.  Returns True when
        the close order was accepted.
        """
        shares = abs(position.quantity)

        # Release any protective orders holding the shares, otherwise the
        # market exit is rejected with 40310000 "insufficient qty".
        self._release_shares_for_exit(position.symbol, shares)

        if not self.close_position_at_market(position, reason):
            return False

        session_summary['positions_exited'] += 1
        self._record_order(
            session_summary, symbol=position.symbol,
            action='CLOSE', shares=shares,
            order_type='exit',
            strategy=getattr(position, 'strategy_name', None),
            reason=reason)
        return True

    def close_position_at_market(self, position: Position, reason: str) -> bool:
        """Place a market close for ``position``, wait for the fill, record it.

        Waits (bounded) for the broker to report ``filled_avg_price`` and hands
        that price to ``PositionsManager.close_position``.  Without this the
        realized return was computed from a *heuristic* exit price (the OCO
        stop/take-profit target), which materially misstated P&L — e.g. a
        position that actually filled at $14.19 was recorded at the $15.17 stop.

        Falls back to the previous behaviour (``exit_price=None``) when the fill
        cannot be confirmed, so a slow/absent fill never loses the exit.
        """
        symbol = position.symbol
        side = getattr(position, 'side', 'long')
        shares = abs(position.quantity)

        order_id = self.place_market_close_order(symbol, shares, reason, side)
        if order_id is None:
            logger.error(
                "Failed to close %s at market (%s)", symbol, reason)
            return False

        fill_price, fill_status = self._wait_for_order_fill_status(order_id)
        if fill_price is not None:
            logger.info(
                "Confirmed exit fill for %s: %d shares @ $%.2f (order %s)",
                symbol, shares, fill_price, order_id)
        elif fill_status in _TERMINAL_ORDER_STATUSES:
            # Rejected/canceled/expired: the position is still open at the
            # broker — do NOT mark it closed locally.
            logger.error(
                "Close order %s for %s reached terminal status '%s' without "
                "a fill — position NOT closed", order_id, symbol, fill_status)
            return False
        else:
            logger.warning(
                "Close order %s for %s not confirmed filled (status=%s) — "
                "closing locally with estimated exit price",
                order_id, symbol, fill_status)
            if not self.dry_run:
                self._exit_orders[symbol] = order_id

        if not self.dry_run:
            position.exit_reason = reason
            if fill_price is not None:
                self._positions_manager.close_position(
                    symbol, exit_price=fill_price)
            else:
                self._positions_manager.close_position(symbol)
        return True

    def calculate_todays_stop_loss_and_take_profit(self, position: Position) -> Tuple[float, float]:
        """
        Calculate today's stop loss and take profit / cover prices.

        For long positions: stop_loss below entry, take_profit above entry (RSI-implied via rsi_upper).
        For short positions: stop_loss above entry, take_profit (cover) below entry (RSI-implied via rsi_lower).

        Args:
            position: Current position
        Returns:
            Tuple of (stop_loss_price, take_profit_price)
        """
        try:
            side = getattr(position, 'side', 'long')

            # Get historical data for RSI calculation (use cache)
            data = self._fetch_ohlcv_once(
                position.symbol, position.rsi_period * 3)

            if side == "short":
                # Short: target RSI lower bound for cover price
                target_rsi = position.rsi_lower
                target_price = RSIStrategy.calculate_price_for_target_rsi(
                    data, target_rsi, position.rsi_period
                )

                if target_price is not None:
                    logger.info("Calculated cover price for %s based on RSI=%d: $%.2f",
                                position.symbol, target_rsi, target_price)
                else:
                    logger.warning(
                        "Could not calculate RSI cover price for %s", position.symbol)
                    default_stop = position.entry_price * \
                        (1 + globalConfig.STOP_LOSS_PCT)
                    default_take = position.entry_price * \
                        (1 - globalConfig.TAKE_PROFIT_PCT)
                    return default_stop, default_take

                current_price = self._get_current_price(position.symbol)
                if current_price is None:
                    default_stop = position.entry_price * \
                        (1 + globalConfig.STOP_LOSS_PCT)
                    default_take = position.entry_price * \
                        (1 - globalConfig.TAKE_PROFIT_PCT)
                    return default_stop, default_take

                # Cover price must be BELOW entry (profitable short); validate.
                if target_price >= position.entry_price:
                    take_profit_price = round(
                        position.entry_price * (1 - globalConfig.TAKE_PROFIT_PCT), 2)
                else:
                    take_profit_price = round(target_price, 2)

                stop_loss_price = round(
                    position.entry_price * (1 + globalConfig.STOP_LOSS_PCT), 2)

                logger.info("Short %s: stop loss=$%.2f, cover=$%.2f",
                            position.symbol, stop_loss_price, take_profit_price)
                return stop_loss_price, take_profit_price

            else:
                # Long: original logic — target RSI upper bound for take-profit
                target_price = RSIStrategy.calculate_price_for_target_rsi(
                    data, position.rsi_upper, position.rsi_period
                )

                if target_price is not None:
                    logger.info("Calculated target price for %s based on $%.2f RSI: $%.2f",
                                position.symbol, position.rsi_upper, target_price)
                else:
                    logger.warning(
                        "Could not calculate RSI target price for %s", position.symbol)
                    default_stop = (position.entry_price * (1 - globalConfig.STOP_LOSS_PCT)
                                    if position.stop_loss_price is None
                                    else position.stop_loss_price)
                    default_take = (position.entry_price * (1 + globalConfig.TAKE_PROFIT_PCT)
                                    if position.take_profit_price is None
                                    else position.take_profit_price)
                    return default_stop, default_take

                current_price = self._get_current_price(position.symbol)
                if current_price is None:
                    default_stop = (position.entry_price * (1 - globalConfig.STOP_LOSS_PCT)
                                    if position.stop_loss_price is None
                                    else position.stop_loss_price)
                    default_take = (position.entry_price * (1 + globalConfig.TAKE_PROFIT_PCT)
                                    if position.take_profit_price is None
                                    else position.take_profit_price)
                    return default_stop, default_take

                if target_price <= position.entry_price:
                    # RSI target at/below entry: anchor the take-profit to
                    # entry, not current price. Anchoring to current price
                    # can push the take-profit below the entry-anchored
                    # stop-loss when the position is underwater.
                    take_profit_price = round(
                        position.entry_price * (1 + globalConfig.TAKE_PROFIT_PCT), 2)
                elif target_price <= current_price:
                    take_profit_price = round(current_price * (1.0005), 2)
                else:
                    take_profit_price = round(target_price, 2)

                stop_loss_price = round(
                    position.entry_price * (1 - globalConfig.STOP_LOSS_PCT), 2)

                # Defensive: never return an inverted long SL/TP pair.
                if take_profit_price <= stop_loss_price:
                    take_profit_price = round(
                        position.entry_price * (1 + globalConfig.TAKE_PROFIT_PCT), 2)

                logger.info("Calculated new stop loss: $%.2f and take profit: $%.2f for %s",
                            stop_loss_price, take_profit_price, position.symbol)
                return stop_loss_price, take_profit_price

        except Exception as e:
            logger.error(
                "Error calculating stop loss and take profit for %s: %s",
                position.symbol, e)
            side = getattr(position, 'side', 'long')
            if side == "short":
                default_stop = position.entry_price * \
                    (1 + globalConfig.STOP_LOSS_PCT)
                default_take = position.entry_price * \
                    (1 - globalConfig.TAKE_PROFIT_PCT)
            else:
                default_stop = (position.entry_price * (1 - globalConfig.STOP_LOSS_PCT)
                                if position.stop_loss_price is None
                                else position.stop_loss_price)
                default_take = (position.entry_price * (1 + globalConfig.TAKE_PROFIT_PCT)
                                if position.take_profit_price is None
                                else position.take_profit_price)
            return default_stop, default_take

    # -- protective-order helpers (cancel / await-qty-release) ---------------

    def _get_active_orders_for_symbol(self, symbol: str) -> List[Any]:
        """Return every non-terminal order for ``symbol``.

        Deliberately queries ``QueryOrderStatus.ALL`` rather than ``.OPEN``:
        Alpaca's OPEN filter OMITS ``held`` orders — exactly the orders that
        reserve a position's shares while the market is closed.  Missing them
        meant the cancel/replace logic chased stale orders, never released the
        qty, and left positions without protection.
        """
        if self.trading_client is None:
            return []

        try:
            orders = self.trading_client.get_orders(filter=GetOrdersRequest(
                status=QueryOrderStatus.ALL, limit=500))
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.warning("Error fetching orders for %s: %s", symbol, e)
            return []

        # Guard against a non-sequence response (e.g. a mock/None) so callers
        # can iterate the result unconditionally.
        if not isinstance(orders, (list, tuple)):
            return []

        active: List[Any] = []
        for order in orders:
            order_symbol = getattr(order, 'symbol', None) or (
                order.get('symbol') if isinstance(order, dict) else None)
            if order_symbol != symbol:
                continue
            if _status_str(getattr(order, 'status', None)) in _TERMINAL_ORDER_STATUSES:
                continue
            active.append(order)
        return active

    def _cancel_open_orders_for_symbol(self, symbol: str) -> List[str]:
        """Cancel every active order for ``symbol``; return the cancelled order ids.

        Returns the ids so the caller can wait for them to actually settle and
        release the shares they were holding.
        """
        if self.trading_client is None:
            return []

        cancelled: List[str] = []
        for order in self._get_active_orders_for_symbol(symbol):
            order_id = getattr(order, 'id', None) or (
                order.get('id') if isinstance(order, dict) else None)
            if not order_id:
                continue
            try:
                logger.info(
                    "Cancelling existing order %s for %s", order_id, symbol)
                self.trading_client.cancel_order_by_id(order_id)
                cancelled.append(str(order_id))
            except Exception as e:  # pylint: disable=broad-exception-caught
                # A cancel race ("order already canceled"/"pending cancel") is
                # expected when a previous cycle already requested the cancel.
                logger.warning(
                    "Cancel failed for order %s (%s): %s", order_id, symbol, e)

        return cancelled

    def _wait_for_orders_cancelled(self, order_ids: List[str],
                                   timeout: float = 20.0,
                                   poll_interval: float = 0.5,
                                   unreadable_ok: bool = True) -> bool:
        """Block until every order id reports a qty-releasing status (bounded).

        Returns True if all orders settled before ``timeout``.  Orders that
        cannot be polled are dropped from the wait so a single API hiccup
        cannot wedge the whole trading cycle — the caller's submit-retry loop
        remains the final safety net.  With ``unreadable_ok=False`` they stay
        pending instead: an entry whose status is unknown may still fill.
        """
        if not order_ids or self.trading_client is None:
            return True

        deadline = time.monotonic() + timeout
        pending = {str(oid) for oid in order_ids}

        while pending and time.monotonic() < deadline:
            for order_id in list(pending):
                try:
                    order = self.trading_client.get_order_by_id(order_id)
                    status = _status_str(getattr(order, 'status', None))
                except Exception as e:  # pylint: disable=broad-exception-caught
                    logger.warning(
                        "Could not poll order %s for cancel status: %s",
                        order_id, e)
                    if unreadable_ok:
                        pending.discard(order_id)
                    continue

                if status in _QTY_RELEASING_STATUSES:
                    pending.discard(order_id)

            if pending:
                time.sleep(poll_interval)

        if pending:
            logger.warning(
                "Timed out (%.0fs) waiting for orders to release qty: %s",
                timeout, sorted(pending))
            return False
        return True

    def _get_position_qty_available(self, symbol: str) -> Optional[float]:
        """Return broker-reported tradeable qty for ``symbol``.

        ``None`` means "unknown" (no position, transient error, or the SDK
        does not expose the field) — callers keep polling / fall through.
        """
        if self.trading_client is None:
            return None
        try:
            position = self.trading_client.get_open_position(symbol)
        except Exception:  # pylint: disable=broad-exception-caught
            # Most commonly: no open position for this symbol.
            return None

        raw = getattr(position, 'qty_available', None)
        if raw is None:
            return None
        try:
            return abs(float(raw))
        except (TypeError, ValueError):
            return None

    def _wait_for_position_qty_available(self, symbol: str, shares: float,
                                         timeout: float = 20.0,
                                         poll_interval: float = 0.5) -> bool:
        """Block until ``symbol`` reports at least ``shares`` tradeable shares.

        This is the authoritative signal that a just-cancelled protective order
        has released the position's shares and a replacement can be submitted.
        """
        required = abs(float(shares))
        deadline = time.monotonic() + timeout
        last_available: Optional[float] = None

        while time.monotonic() < deadline:
            available = self._get_position_qty_available(symbol)
            if available is not None:
                last_available = available
                if available >= required - 1e-6:
                    return True
            time.sleep(poll_interval)

        logger.warning(
            "Timed out (%.0fs) waiting for tradeable qty on %s: "
            "need %.0f, available %s",
            timeout, symbol, required,
            'unknown' if last_available is None else f'{last_available:.0f}')
        return False

    def _submit_oco_with_retry(self, oco_order: Any, symbol: str, shares: float,
                               attempts: int = 4, base_delay: float = 2.0) -> Any:
        """Submit an OCO order, retrying while Alpaca still holds the shares.

        A cancel can settle asynchronously, so even after our explicit wait the
        broker may momentarily still report ``insufficient qty``.  Each retry
        re-waits for the release (with a growing budget) before resubmitting.

        Raises the final error if every attempt fails.
        """
        if self.trading_client is None:
            raise RuntimeError(
                "Trading client not available - cannot submit order")

        last_error: Optional[Exception] = None
        for attempt in range(1, attempts + 1):
            try:
                return self._submit_order(oco_order)
            except Exception as e:  # pylint: disable=broad-exception-caught
                if not _is_insufficient_qty_error(e):
                    raise
                last_error = e
                logger.warning(
                    "OCO submit for %s still blocked by held qty "
                    "(attempt %d/%d): %s", symbol, attempt, attempts, e)
                if attempt == attempts:
                    break
                self._wait_for_position_qty_available(
                    symbol, shares, timeout=base_delay * attempt + 5.0)
                time.sleep(base_delay)

        assert last_error is not None
        raise last_error

    def place_oco_close_order(self, symbol: str, shares: float, stop_loss_price: float, take_profit_price: float, side: str = "long") -> bool:
        """
        Place an OCO (One Cancels Other) close order for an existing position.

        Supports both long and short positions:
        - Long: places a SELL OCO (take-profit above entry, stop-loss below entry)
        - Short: places a BUY OCO (cover at take-profit below entry, stop-loss above entry)

        Args:
            symbol: Stock symbol to close
            shares: Number of shares to close
            stop_loss_price: Stop loss price (below entry for long, above entry for short)
            take_profit_price: Take profit / cover price (above entry for long, below entry for short)
            side: Position side — "long" or "short" (default: "long")

        Returns:
            True if order was placed successfully
        """
        try:
            if self.dry_run:
                # Dry run mode - simulate order placement
                action = "sell" if side == "long" else "buy (cover)"
                logger.info(
                    "🔍 DRY RUN: Would place OCO %s order for %d shares of %s (%s)",
                    action, shares, symbol, side)
                logger.info("🔍 DRY RUN: Stop loss at $%.2f, Take profit at $%.2f",
                            stop_loss_price, take_profit_price)
                return True

            # Validate SL/TP orientation BEFORE cancelling existing orders.
            # An inverted pair would be rejected by Alpaca, but only after we
            # have already cancelled the (still-valid) protective orders —
            # leaving the position exposed. Refuse early instead.
            if side == "short":
                if take_profit_price >= stop_loss_price:
                    logger.error(
                        "Refusing OCO for %s: short cover $%.2f must be below stop $%.2f",
                        symbol, take_profit_price, stop_loss_price)
                    return False
            else:
                if stop_loss_price >= take_profit_price:
                    logger.error(
                        "Refusing OCO for %s: long stop $%.2f must be below take-profit $%.2f",
                        symbol, stop_loss_price, take_profit_price)
                    return False

            # Get current price for validation
            current_price = self._get_current_price(symbol)
            if current_price is None:
                logger.error("Could not get current price for %s", symbol)
                return False

            # Refresh the protective OCO.  Ordering matters: a cancel is only
            # safe if the replacement can actually be submitted, otherwise the
            # position ends up with NO protection (the bug this guards against).
            try:
                if self.trading_client is None:
                    logger.error(
                        "Trading client not available - cannot get orders")
                    return False

                required_shares = abs(float(shares))
                available = self._get_position_qty_available(symbol)
                shares_are_free = (
                    available is not None and available >= required_shares - 1e-6)

                if not shares_are_free:
                    # The shares are reserved by existing order(s). Refuse to
                    # cancel orders that cannot be replaced right now —
                    # cancelling a `held` (market-closed) or already
                    # `pending_cancel` order does not release the qty, so the
                    # replacement would be rejected and the position would be
                    # left unprotected.
                    market_open = is_regular_trading_hours()
                    blockers = [
                        str(getattr(o, 'id', None) or '?')
                        for o in self._get_active_orders_for_symbol(symbol)
                        if _status_str(getattr(o, 'status', None))
                        in _UNREPLACEABLE_ORDER_STATUSES
                        and not (market_open and
                                 _status_str(getattr(o, 'status', None)) == 'held')
                    ]
                    if blockers:
                        logger.warning(
                            "Skipping OCO refresh for %s: existing protective "
                            "order(s) %s cannot be cancelled/replaced now "
                            "(market closed or cancel already pending; "
                            "available qty=%s of %.0f). Keeping current "
                            "protection.", symbol, blockers, available,
                            required_shares)
                        return False

                    cancelled_ids = self._cancel_open_orders_for_symbol(symbol)
                    if cancelled_ids and not self._wait_for_orders_cancelled(
                            cancelled_ids):
                        logger.warning(
                            "Aborting OCO refresh for %s: cancelled order(s) "
                            "%s never settled — not resubmitting, so any "
                            "remaining protection stays in place.",
                            symbol, cancelled_ids)
                        return False
            except Exception as e:
                logger.warning(
                    "Error cancelling existing orders for %s: %s", symbol, e)

            # Confirm the broker reports the shares as tradeable before
            # relying on the submit-retry loop below.
            self._wait_for_position_qty_available(symbol, shares)

            # Determine order side based on position direction.
            # Long → SELL to close; Short → BUY to cover.
            if side == "short":
                order_side = OrderSide.BUY
                action_label = "buy (cover)"
            else:
                order_side = OrderSide.SELL
                action_label = "sell"

            # Create OCO order according to Alpaca documentation
            # OCO orders must be limit orders with take_profit and stop_loss parameters
            client_order_id = self._make_unique_client_order_id(
                generate_client_order_id(
                    symbol,
                    "BUY" if order_side == OrderSide.BUY else "SELL",
                    datetime.now(),
                )
            )
            oco_order = LimitOrderRequest(
                symbol=symbol,
                qty=shares,
                side=order_side,
                type=OrderType.LIMIT,  # Must be limit for OCO
                time_in_force=TimeInForce.GTC,
                order_class=OrderClass.OCO,
                # For OCO orders, the take-profit leg's limit_price IS the
                # primary limit; do NOT set a top-level limit_price or the
                # API will treat this as a plain limit order and drop the
                # stop-loss leg.
                take_profit=TakeProfitRequest(limit_price=take_profit_price),
                # Plain stop (market on trigger): a stop-limit never fills when
                # price gaps through the limit, leaving the position unprotected.
                stop_loss=StopLossRequest(stop_price=stop_loss_price),
                client_order_id=client_order_id,
            )

            # Submit the order (retries while the broker still holds the qty)
            if self.trading_client is None:
                logger.error(
                    "Trading client not available - cannot submit order")
                return False

            order = self._submit_oco_with_retry(oco_order, symbol, shares)
            placed_order_id = getattr(order, 'id', None)
            logger.info("Order placed successfully: %s", placed_order_id)

            logger.info(
                "OCO %s order placed for %d shares of %s (%s)",
                action_label, shares, symbol, side)
            logger.info("Take profit limit: $%.2f, Stop loss: $%.2f",
                        take_profit_price, stop_loss_price)

            try:
                storage.save_orders([
                    Order(
                        client_order_id=client_order_id,
                        order_id=placed_order_id,
                        symbol=symbol,
                        side="buy" if order_side == OrderSide.BUY else "sell",
                        qty=float(shares),
                        order_type="limit",
                        order_class="oco",
                        status="new",
                        stop_price=stop_loss_price,
                        limit_price=take_profit_price,
                        submitted_at=utc_now(),
                        leg="oco",
                    )
                ])
            except Exception as e:
                logger.error("Error saving OCO order to storage for %s: %s",
                             symbol, e)

            return True

        except Exception as e:
            action = "buy (cover)" if side == "short" else "sell"
            error_msg = "Error placing OCO %s order for %s: %s" % (
                action, symbol, e)
            if self.dry_run:
                error_msg = "🔍 DRY RUN: " + error_msg
            logger.error(error_msg)
            return False

    def place_market_sell_order(self, symbol: str, shares: float, reason: str = "manual", side: str = "long") -> bool:
        """
        Place a simple market close order (used for max-hold-day forced exits).

        Boolean convenience wrapper around :meth:`place_market_close_order`.
        Callers that need the broker order id (to wait for the fill price)
        should call that method directly.

        Args:
            symbol: Stock symbol to close
            shares: Number of shares to close (absolute value)
            reason: Human-readable reason for the exit (for logging)
            side: Position side — "long" (default) or "short"

        Returns:
            True if the order was placed successfully
        """
        return self.place_market_close_order(
            symbol, shares, reason, side) is not None

    def place_market_close_order(self, symbol: str, shares: float, reason: str = "manual", side: str = "long",
                                 trim: bool = False) -> Optional[str]:
        """
        Place a market close order and return the broker order id.

        Closes a long with a market SELL, or a short with a market BUY (cover).
        Returning the order id lets the caller wait for ``filled_avg_price`` so
        the realized return reflects the *actual* fill rather than a heuristic
        (see ``positions.close_position``).

        Args:
            symbol: Stock symbol to close
            shares: Number of shares to close (absolute value)
            reason: Human-readable reason for the exit (for logging)
            side: Position side — "long" (default) or "short"
            trim: The order only reduces the position. Its id is tagged so
                that it is never mistaken for the fill that closed it.

        Returns:
            The broker order id, or None if the order could not be placed.
        """
        is_short = side == "short"
        order_side = OrderSide.BUY if is_short else OrderSide.SELL
        action = "buy (cover)" if is_short else "sell"
        side_tag = TRIM_SIDE_TAG if trim else "BUY" if is_short else "SELL"
        side_label = "buy" if is_short else "sell"

        try:
            if self.dry_run:
                logger.info(
                    "🔍 DRY RUN: Would place market %s for %d shares of %s (reason: %s)",
                    action, shares, symbol, reason)
                # Sentinel so the dry-run path still reports success; there is
                # no real order to poll for a fill.
                return f"dry-run-{symbol}"

            if self.trading_client is None:
                logger.error(
                    "Trading client not available — cannot place %s order for %s",
                    action, symbol)
                return None

            client_order_id = self._make_unique_client_order_id(
                generate_client_order_id(symbol, side_tag, datetime.now())
            )

            order_request = MarketOrderRequest(
                symbol=symbol,
                qty=shares,
                side=order_side,
                time_in_force=TimeInForce.DAY,
                client_order_id=client_order_id,
            )
            try:
                order = self._submit_order(order_request)
            except Exception as submit_exc:  # pylint: disable=broad-exception-caught
                if 'cannot open a short sell' not in str(submit_exc).lower():
                    raise
                # A close SELL was interpreted as opening a short because a
                # stale entry BUY is still live. Cancel the blocker(s) and
                # retry once.
                logger.warning(
                    "Close for %s blocked by an open entry order; cancelling "
                    "blocking orders and retrying once", symbol)
                cancelled = self._cancel_open_orders_for_symbol(symbol)
                if cancelled:
                    self._wait_for_orders_cancelled(cancelled)
                order = self._submit_order(order_request)
            placed_order_id = getattr(order, 'id', None)
            logger.info("Market %s order placed for %d shares of %s (reason: %s) — order %s",
                        action, shares, symbol, reason, placed_order_id)

            try:
                storage.save_orders([
                    Order(
                        client_order_id=client_order_id,
                        order_id=placed_order_id,
                        symbol=symbol,
                        side=side_label,
                        qty=float(shares),
                        order_type="market",
                        order_class="simple",
                        status="new",
                        submitted_at=utc_now(),
                        leg="market_exit",
                    )
                ])
            except Exception as e:
                logger.error("Error saving market close order to storage for %s: %s",
                             symbol, e)

            return str(placed_order_id) if placed_order_id is not None else None

        except Exception as e:
            logger.error(
                "Error placing market %s order for %s: %s", action, symbol, e)
            return None

    # Waits before looking again for an order whose submit got no answer.
    LOST_SUBMIT_LOOKUP_DELAYS = (1.0, 2.0, 4.0)

    def _submit_order(self, request: Any) -> Any:
        """Submit once; if the call fails, check whether the broker has it.

        A dropped connection (or a gateway retry rejected as a duplicate id)
        raises although the order was accepted. Treating that as a failure
        made the caller submit it again under a new client_order_id.
        """
        assert self.trading_client is not None
        try:
            return self.trading_client.submit_order(request)
        except Exception as e:  # pylint: disable=broad-exception-caught
            wanted = getattr(request, 'client_order_id', None)
            order = self._get_broker_order_by_client_id(wanted)
            if wanted and isinstance(e, OSError):
                # No answer at all: the lookup can fail for the same reason.
                for delay in self.LOST_SUBMIT_LOOKUP_DELAYS:
                    if order is not None:
                        break
                    time.sleep(delay)
                    order = self._get_broker_order_by_client_id(wanted)
            if order is None or getattr(
                    order, 'client_order_id', None) != wanted:
                raise
            logger.warning("Submit of %s raised (%s) but the broker has the "
                           "order — using it", wanted, e)
            return order

    def _wait_for_order_fill(self, order_id: Optional[str],
                             timeout: float = 15.0,
                             poll_interval: float = 0.5) -> Optional[float]:
        """Price-only wrapper around :meth:`_wait_for_order_fill_status`."""
        return self._wait_for_order_fill_status(
            order_id, timeout, poll_interval)[0]

    def _wait_for_order_fill_status(
            self, order_id: Optional[str], timeout: float = 15.0,
            poll_interval: float = 0.5) -> Tuple[Optional[float], str]:
        """Wait (bounded) for a close order to fill; return its average fill price.

        Market orders normally fill in well under a second, but the fill is not
        immediately visible on the submit response.  Polling gives the realized
        return a real fill price instead of a heuristic fallback.

        Returns ``(fill_price, status)``. ``fill_price`` is ``None`` when the
        order has not filled within ``timeout`` (or cannot be polled); the
        status lets callers tell a terminal rejection/cancel from a timeout
        (``'unknown'`` when the order could not be polled).
        """
        if not order_id or self.trading_client is None or self.dry_run:
            return None, 'unknown'

        deadline = time.monotonic() + timeout
        last_status = None
        while time.monotonic() < deadline:
            try:
                order = self.trading_client.get_order_by_id(order_id)
            except Exception as e:  # pylint: disable=broad-exception-caught
                logger.warning(
                    "Could not poll order %s for fill: %s", order_id, e)
                return None, 'unknown'

            status = _status_str(getattr(order, 'status', None))
            last_status = status
            filled_price = getattr(order, 'filled_avg_price', None)
            if status == 'filled' and filled_price is not None:
                try:
                    return float(filled_price), status
                except (TypeError, ValueError):
                    return None, status

            if status in _TERMINAL_ORDER_STATUSES:
                # Cancelled/expired/rejected — it will never fill.
                logger.warning(
                    "Close order %s reached terminal status '%s' without a fill",
                    order_id, status)
                return None, status

            time.sleep(poll_interval)

        logger.warning(
            "Close order %s not filled within %.0fs (last status=%s); "
            "falling back to estimated exit price",
            order_id, timeout, last_status)
        return None, last_status or 'unknown'

    def _wait_for_entry_fill(self, order_id: Optional[str],
                             timeout: float = 5.0,
                             poll_interval: float = 0.5):
        """Poll an entry order; return ``(fill_price, filled_qty, status)``.

        Unlike :meth:`_wait_for_order_fill` (exit path), this surfaces the
        order status so the caller can distinguish a terminal rejection from
        an order that is merely still queued, and reports the filled quantity
        so partial fills are protected correctly.
        """
        if not order_id or self.trading_client is None or self.dry_run:
            return None, None, 'unknown'

        deadline = time.monotonic() + timeout
        last_status = 'unknown'
        while time.monotonic() < deadline:
            try:
                order = self.trading_client.get_order_by_id(order_id)
            except Exception as e:  # pylint: disable=broad-exception-caught
                logger.warning(
                    "Could not poll entry order %s: %s", order_id, e)
                return None, None, 'unknown'

            status = _status_str(getattr(order, 'status', None)) or last_status
            last_status = status
            filled_price = getattr(order, 'filled_avg_price', None)
            filled_qty = getattr(order, 'filled_qty', None)

            if status == 'filled' and filled_price is not None:
                try:
                    price = float(filled_price)
                except (TypeError, ValueError):
                    return None, None, status
                try:
                    qty = float(filled_qty) if filled_qty is not None else None
                except (TypeError, ValueError):
                    qty = None
                return price, qty, status

            if status in _TERMINAL_ORDER_STATUSES:
                return None, None, status

            time.sleep(poll_interval)

        return None, None, last_status

    def _requery_entry_fill(
            self, order_id: Optional[str]) -> Tuple[Optional[float], Optional[float]]:
        """Re-read an entry order after a cancel; return ``(avg_price, filled_qty)``.

        Returns ``(None, None)`` when nothing filled or the order cannot be
        read.
        """
        if not order_id or self.trading_client is None or self.dry_run:
            return None, None
        try:
            order = self.trading_client.get_order_by_id(order_id)
            qty = float(getattr(order, 'filled_qty', None) or 0)
            price = getattr(order, 'filled_avg_price', None)
            if qty > 0 and price is not None:
                return float(price), qty
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.error(
                "Could not re-query entry order %s after cancel: %s",
                order_id, e)
        return None, None

    def _cancel_entry_order(self, order_id: Optional[str]) -> None:
        """Best-effort cancel of an entry order that did not fill in time."""
        if not order_id or self.trading_client is None or self.dry_run:
            return
        try:
            self.trading_client.cancel_order_by_id(order_id)
            logger.warning("Cancelled unfilled entry order %s", order_id)
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.warning("Could not cancel entry order %s: %s", order_id, e)

    def update_portfolio_orders(self, session_summary: Dict[str, Any], current_positions: List[Position]) -> Dict[str, Any]:
        """
        Update existing positions with today's stop loss and take profit orders.
        Enforces max hold days — positions held beyond MAX_HOLD_DAYS are force-closed.
        Args:
            session_summary: Dictionary to store session summary
            current_positions: List of current positions
        Returns:
            Updated session summary with orders placed. ``exits_failed`` lists
            symbols whose exit or stop refresh did not go through.
        """
        failed = session_summary.setdefault('exits_failed', [])
        # First pass: force-close positions that have exceeded max hold days.
        # This matches the backtest's max-hold-day exit for backtest/live parity.
        # Intraday positions are excluded — their exits are bar-engine-managed.
        # Portfolio-strategy positions are excluded too — their exits are the
        # strategy's rebalance (no max hold, no SL/TP).
        daily_positions = [
            p for p in current_positions
            if not getattr(p, 'intraday', False)
            and not _strategy_is_portfolio(getattr(p, 'strategy_name', None))
            # A close order is still working: replacing it risks a double exit.
            and p.symbol not in self._exit_orders]
        now = datetime.now(timezone.utc)
        positions_to_close = []
        for position in daily_positions:
            days_held = (now - ensure_utc(position.entry_date)).days
            if days_held >= globalConfig.MAX_HOLD_DAYS:
                logger.info(
                    "⏰ Position %s held for %d days (max: %d) — force closing",
                    position.symbol, days_held, globalConfig.MAX_HOLD_DAYS)
                if self._force_close_position(
                        session_summary, position, "max_hold_days"):
                    positions_to_close.append(position.symbol)
                else:
                    # The second pass puts a stop back on it.
                    failed.append(position.symbol)

        # Second pass: update remaining open positions with new OCO orders.
        active_positions = [
            p for p in daily_positions if p.symbol not in positions_to_close
        ]
        for position in active_positions:
            # Calculate today's stop loss and take profit based on current
            # price. Do NOT write them onto the position yet: if the broker
            # rejects the OCO (or we skip the refresh because the shares are
            # held), persisting them would leave position_snapshots advertising
            # levels Alpaca does not actually have.
            new_stop, new_take = self.calculate_todays_stop_loss_and_take_profit(
                position)

            pos_side = getattr(position, 'side', 'long')

            # Breached-stop guard: the stop is anchored to the entry price, so
            # a position that has moved past STOP_LOSS_PCT already has a
            # triggered stop. Submitting it provides no working protection —
            # Alpaca cancels the OCO take-profit leg and keeps only an
            # already-live stop — so the position would run past its risk
            # limit. Exit at market instead.
            try:
                current_price = self._get_current_price(position.symbol)
            except Exception:  # pylint: disable=broad-exception-caught
                current_price = None

            if self._is_stop_breached(pos_side, new_stop, current_price):
                logger.warning(
                    "⛔ %s %s stop already breached (stop $%.2f vs market "
                    "$%.2f) — force closing instead of placing an invalid stop",
                    pos_side, position.symbol, float(new_stop),
                    float(current_price))
                if not self._force_close_position(
                        session_summary, position, "stop_loss_breached"):
                    failed.append(position.symbol)
                continue

            if self.dry_run:
                position.stop_loss_price = new_stop
                position.take_profit_price = new_take
                logger.info("🔍 DRY RUN: Would update stop loss for %s to $%.2f and take profit to $%.2f",
                            position.symbol, new_stop, new_take)
            elif self.place_oco_close_order(position.symbol, abs(position.quantity), new_stop, new_take, side=pos_side):
                # Only advertise the new levels once the broker accepted them,
                # so the stored snapshot always matches the live OCO.
                position.stop_loss_price = new_stop
                position.take_profit_price = new_take
                session_summary['orders_placed'] += 1
                self._record_order(
                    session_summary, symbol=position.symbol,
                    action='OCO', shares=abs(position.quantity),
                    order_type='oco',
                    strategy=getattr(position, 'strategy_name', None),
                    reason='update_sl_tp')
            else:
                logger.warning(
                    "Kept existing SL/TP for %s in storage — OCO refresh did "
                    "not succeed (intended stop $%.2f, take $%.2f)",
                    position.symbol, float(new_stop), float(new_take))
                failed.append(position.symbol)
        return session_summary

    # Retry failed exits every tick for this long after the open, then only
    # every EXIT_SLOW_RETRY_MINUTES for the rest of the session.
    EXIT_FAST_RETRY_MINUTES = 60.0
    EXIT_SLOW_RETRY_MINUTES = 30.0

    def has_unconfirmed_exits(self) -> bool:
        """True while a submitted close order still needs following up."""
        return bool(self._exit_orders)

    def unconfirmed_exit_symbols(self) -> List[str]:
        """Symbols whose submitted close order has not been seen to fill."""
        return sorted(self._exit_orders)

    def _follow_up_exits(self) -> bool:
        """Check close orders that had not filled in time.

        Filled: done. Dead without a full fill: the position is reopened
        locally so it is exited or protected again. Still working (or not
        pollable): left alone. Returns True if any position was reopened.
        """
        reopened = False
        for symbol, order_id in list(self._exit_orders.items()):
            try:
                order = self.trading_client.get_order_by_id(order_id)
            except Exception as e:  # pylint: disable=broad-exception-caught
                logger.warning(
                    "Could not check close order %s for %s: %s",
                    order_id, symbol, e)
                continue
            status = _status_str(getattr(order, 'status', None))
            if status == 'filled':
                logger.info("Close order %s for %s filled", order_id, symbol)
                del self._exit_orders[symbol]
            elif status in _TERMINAL_ORDER_STATUSES:
                logger.error(
                    "🚨 Close order %s for %s ended '%s' without a full fill "
                    "— position is open again", order_id, symbol, status)
                del self._exit_orders[symbol]
                self._positions_manager.reopen_failed_close(symbol)
                self._exits_handled.discard(symbol)
                reopened = True
        return reopened

    def manage_open_positions(self, as_of: Optional[datetime] = None) -> Dict[str, Any]:
        """Run the day's exits and stop/take-profit refresh after the open.

        Called by the bar-loop worker each regular-hours tick until ``done``.
        The overnight cycle cannot do this: cancels only settle once the
        market opens. Executes deferred opposite-signal exits, max-hold and
        breached-stop exits, then refreshes every remaining position's OCO.
        Symbols that fail are retried on later ticks; handled ones are not
        touched again that day.
        """
        from utils.calendar import to_eastern  # pylint: disable=import-outside-toplevel
        summary: Dict[str, Any] = {
            'orders_placed': 0, 'positions_exited': 0, 'errors': [],
            'orders': [], 'exits_failed': [], 'done': True,
            # False while waiting for the next retry: nothing was tried.
            'attempted': False}
        if self.dry_run or not is_regular_trading_hours(as_of):
            return summary

        minutes_open = self._minutes_since_open(as_of) or 0.0
        today = to_eastern(as_of).date().isoformat()
        if self._exits_date != today:
            self._exits_date = today
            self._exits_handled = set()
            self._exits_last_attempt = None
        reopened = self._follow_up_exits()
        last = self._exits_last_attempt
        waiting = (
            minutes_open < float(getattr(
                globalConfig, 'QUEUED_ENTRY_START_DELAY_MINUTES', 0) or 0)
            or (last is not None
                and minutes_open > self.EXIT_FAST_RETRY_MINUTES
                and minutes_open - last < self.EXIT_SLOW_RETRY_MINUTES))
        if waiting and not reopened:
            summary['done'] = False
            return summary
        self._exits_last_attempt = minutes_open
        summary['attempted'] = True

        try:
            positions = self._positions_manager.get_and_reconcile_positions()
        except PositionsFetchError as e:
            logger.error("Exit management: broker positions unavailable: %s", e)
            summary['errors'].append(str(e))
            summary['done'] = False
            return summary

        pending = [p for p in positions or []
                   if not p.closed and p.symbol not in self._exits_handled
                   and p.symbol not in self._exit_orders]

        exited, retry = set(), set()
        for position in pending:
            side = self._deferred_opposite_exits.get(position.symbol)
            if side is None:
                continue
            if side == getattr(position, 'side', 'long'):
                if not self._force_close_position(
                        summary, position, "opposite_signal"):
                    # Left for update_portfolio_orders below to re-protect.
                    retry.add(position.symbol)
                    if _strategy_is_portfolio(
                            getattr(position, 'strategy_name', None)):
                        self._restore_protection(position)
                    continue
                exited.add(position.symbol)
        # Keep only the exits still to be done; the rest ran or are stale.
        self._deferred_opposite_exits = {
            s: d for s, d in self._deferred_opposite_exits.items() if s in retry}

        self.update_portfolio_orders(
            summary, [p for p in pending if p.symbol not in exited])
        retry |= set(summary['exits_failed'])
        self._exits_handled |= {p.symbol for p in pending} - retry

        if self._exit_orders:
            summary['done'] = False
        if retry:
            summary['done'] = False
            logger.error(
                "🚨 Exit or stop refresh failed for %s — will retry",
                ', '.join(sorted(retry)))
        if pending:
            try:
                self._positions_manager.persist_positions()
            except Exception as e:  # pylint: disable=broad-exception-caught
                logger.error("Failed to persist positions after exits: %s", e)
                summary['errors'].append(f"persist: {e}")
        return summary

    def execute_rebalance_plan(self, plan: Any) -> Dict[str, Any]:
        """Carry out a ``portfolio`` strategy's RebalancePlan (RTH only).

        Sells first, then buys on the cash the broker actually reports; see
        ``execution.rebalance``. Buys carry no stop-loss/take-profit, and
        symbols held by any strategy are never opened a second time. Safe to
        call again with a fresh plan after a partial failure.
        """
        return RebalanceExecutor(
            self, globalConfig, lambda: data_provider.get_account_info()
        ).run(plan)

    def buy_for_rebalance(self, strategy: str, symbol: str, shares: int,
                          price: float, score: float = 0.0,
                          add_to_existing: bool = False) -> bool:
        """Open (or add to) an unbracketed long for a portfolio strategy."""
        return self.place_buy_order(TradingOpportunity(
            symbol=symbol, backtest_return=0.0, alpha=0.0, win_rate=0.0,
            entry_price=price, stop_loss_price=None, take_profit_price=None,
            composite_score=score, direction="long", strategy_name=strategy,
            intraday=False, add_to_existing=add_to_existing), shares)

    def trim_position(self, position: Position, shares: int,
                      reason: str) -> Optional[float]:
        """Sell part of ``position``; return the confirmed proceeds.

        None means the sale failed or has not filled yet. An order still
        working is followed up by ``settle_trims`` on later ticks, and
        ``has_working_order`` keeps the symbol from being trimmed twice.
        """
        symbol = position.symbol
        order_id = self.place_market_close_order(
            symbol, shares, reason, getattr(position, 'side', 'long'),
            trim=True)
        if order_id is None:
            return None
        if self.dry_run:
            return 0.0
        self._pending_trims[symbol] = {
            'order_id': order_id, 'position': replace(position),
            'reason': reason}
        self._wait_for_order_fill_status(order_id)
        return self.settle_trims().get(symbol)

    def settle_trims(self) -> Dict[str, float]:
        """Record partial sales whose order has finished.

        Returns symbol -> proceeds for the shares that filled. An order that
        ended with nothing sold is dropped without an entry.
        """
        proceeds: Dict[str, float] = {}
        if self.trading_client is None:
            return proceeds
        for symbol, rec in list(self._pending_trims.items()):
            try:
                order = self.trading_client.get_order_by_id(rec['order_id'])
                status = _status_str(getattr(order, 'status', None))
                quantity = float(getattr(order, 'filled_qty', None) or 0)
                price = float(getattr(order, 'filled_avg_price', None) or 0)
            except Exception as e:  # pylint: disable=broad-exception-caught
                logger.warning("Could not check partial sale %s of %s: %s",
                               rec['order_id'], symbol, e)
                continue
            if status not in _TERMINAL_ORDER_STATUSES:
                continue
            del self._pending_trims[symbol]
            if quantity <= 0 or price <= 0:
                logger.error("Partial sale %s of %s ended '%s' unfilled",
                             rec['order_id'], symbol, status)
                continue
            logger.info("Partial sale of %s: %.0f shares @ $%.2f", symbol,
                        quantity, price)
            self._positions_manager.record_partial_close(
                rec['position'], quantity, price, rec['order_id'],
                rec['reason'])
            proceeds[symbol] = quantity * price
        return proceeds

    def has_unfilled_sales(self) -> bool:
        """True while a close or partial sale has not been confirmed."""
        return bool(self._exit_orders or self._pending_trims)

    def has_working_order(self, symbol: str) -> bool:
        """True while any order for ``symbol`` may still change its size."""
        return (symbol in self._pending_trims or symbol in self._exit_orders
                or self._has_unsettled_entry(symbol)
                or bool(self._get_active_orders_for_symbol(symbol)))

    def unsettled_entry_notionals(self, strategy: str) -> Dict[str, float]:
        """Symbol -> notional of ``strategy``'s entries that may still fill."""
        result: Dict[str, float] = {}
        for rec in self._unsettled_entries.values():
            opp = rec.get('opportunity') or {}
            if opp.get('strategy_name') == strategy:
                result[str(rec.get('symbol'))] = (
                    float(rec.get('shares') or 0)
                    * float(opp.get('entry_price') or 0))
        return result

    def identify_purchases(self, session_summary: Dict[str, Any], backtest_results: List[BacktestResult]) -> Dict[str, Any]:
        """
        Identify new buying opportunities and place orders.
        Args:
            session_summary: Dictionary to store session summary
            backtest_results: List of backtest results
        Returns:
            Updated session summary with new opportunities and orders placed
        """
        # Identify buying opportunities
        opportunities = self.identify_buying_opportunities(backtest_results)
        session_summary['opportunities_found'] = len(opportunities)
        return self._execute_purchases(session_summary, opportunities)

    def _execute_purchases(self, session_summary: Dict[str, Any], opportunities: List[TradingOpportunity]) -> Dict[str, Any]:
        """Execute long entries for a list of opportunities (shared by the daily
        session and the bar loop). Handles opposite-position exits, sizing,
        and order placement."""
        return self._execute_entries(session_summary, opportunities, "long")

    def _execute_shorts(self, session_summary: Dict[str, Any], short_opportunities: List[TradingOpportunity]) -> Dict[str, Any]:
        """Execute short entries for a list of opportunities (shared by the daily
        session and the bar loop)."""
        return self._execute_entries(session_summary, short_opportunities, "short")

    def _execute_entries(
        self,
        session_summary: Dict[str, Any],
        opportunities: List[TradingOpportunity],
        direction: str,
    ) -> Dict[str, Any]:
        """Shared entry flow for long and short directions.

        Handles opposite-position exits, the shortability filter (shorts only),
        sizing via the direction-specific method, order placement, and
        structured order recording. Behavior-identical to the former
        _execute_purchases/_execute_shorts pair.
        """
        is_short = direction == "short"
        exit_action = "SELL" if is_short else "COVER"
        entry_action = "SHORT" if is_short else "BUY"
        sizing_fn = (
            self.calculate_short_position_sizes if is_short
            else self.calculate_position_sizes
        )
        place_fn = self.place_short_order if is_short else self.place_buy_order
        noun = "short-selling" if is_short else "buying"
        arrow = "📉" if is_short else "📥"
        notional_label = "short notional" if is_short else "investment"

        # Partition: opposite-direction holdings are exits, not new entries.
        # Exits do NOT consume new-position slots.
        exit_symbols = {
            op.symbol for op in opportunities
            if self._has_opposite_position(op.symbol, direction)
        }
        for op in opportunities:
            if op.symbol in exit_symbols:
                if self._exit_opposite_position(op.symbol, direction):
                    session_summary['positions_exited'] += 1
                    self._record_order(
                        session_summary, symbol=op.symbol, action=exit_action,
                        order_type='exit', strategy=op.strategy_name,
                        reason='opposite_signal')

        # A queued entry can be retried after its first order filled late, so
        # symbols already held in this direction are dropped here as well.
        entry_opportunities = []
        for op in opportunities:
            if op.symbol in exit_symbols:
                continue
            if self._find_open_position(op.symbol) is not None:
                logger.info("Skipping %s %s: already held", direction, op.symbol)
                continue
            entry_opportunities.append(op)

        # Shortability filter: shorting an asset the broker flags
        # shortable=False is a guaranteed rejection (42210000). Drop those up
        # front so we don't size a position we cannot fill.
        if is_short:
            shortable_entries = []
            for op in entry_opportunities:
                if self._is_shortable(op.symbol):
                    shortable_entries.append(op)
                else:
                    logger.warning(
                        "Skipping short %s: broker reports the asset is not "
                        "shortable", op.symbol)
            entry_opportunities = shortable_entries

        # Calculate position sizes (new entries only)
        position_allocations = sizing_fn(entry_opportunities)

        # Off-hours entry queue: entries cannot be submitted outside regular
        # trading hours (see the RTH guard in _place_order). Instead of
        # dropping the signals, persist them for submission at the next open.
        if position_allocations and self._off_hours_queue_enabled():
            if self._queue_entries(
                    session_summary, position_allocations, direction):
                return session_summary
            # Persistence failed — fall through to placement so the RTH
            # guard records per-order failures as before.

        if position_allocations:
            logger.info("%s Found %d new %s opportunities:",
                        arrow, len(position_allocations), noun)
            total_notional = 0
            for i, (opportunity, shares) in enumerate(position_allocations, 1):
                position_value = shares * opportunity.entry_price
                total_notional += position_value
                logger.info("   %d. %s: %d shares @ $%.2f = $%.2f%s",
                            i, opportunity.symbol, shares, opportunity.entry_price,
                            position_value, " (short)" if is_short else "")
                logger.info("      RSI: %.1f, Alpha: %.3f, Win Rate: %.1f%%",
                            opportunity.current_rsi, opportunity.alpha, opportunity.win_rate * 100)
            logger.info("   Total %s: $%.2f", notional_label, total_notional)

            # Execute entry orders
            for opportunity, shares in position_allocations:
                if place_fn(opportunity, shares):
                    session_summary['orders_placed'] += 1
                    session_summary['new_positions'] += 1
                    self._record_order(
                        session_summary, symbol=opportunity.symbol,
                        action=entry_action, shares=shares,
                        price=opportunity.entry_price, order_type='entry',
                        strategy=opportunity.strategy_name)
                else:
                    self._record_order_failure(session_summary, opportunity.symbol)
        return session_summary

    # -- off-hours entry queue -----------------------------------------------

    def _off_hours_queue_enabled(self) -> bool:
        """True when entries should be queued instead of silently dropped.

        Queueing applies only to non-dry-run cycles outside regular trading
        hours when both RTH enforcement and the queue flag are on.
        """
        return (
            self.enforce_rth_entries
            and bool(getattr(globalConfig, 'QUEUE_OFF_HOURS_ENTRIES', True))
            and not self.dry_run
            and not is_regular_trading_hours()
        )

    def _queue_entries(
        self,
        session_summary: Dict[str, Any],
        position_allocations: List[Tuple[TradingOpportunity, int]],
        direction: str,
    ) -> bool:
        """Persist sized entry opportunities for submission at the next open.

        Only the opportunity is queued — at flush time the entry is re-priced,
        re-sized and re-checked against current positions/budgets, so the
        stored share count is informational.

        If persistence fails, falls back to the previous behaviour (attempting
        the placement, which the RTH guard rejects per-order).
        """
        entry_action = "SHORT" if direction == "short" else "BUY"
        seen: set = set()
        signals: List[Dict[str, Any]] = []
        for opportunity, shares in position_allocations:
            key = (opportunity.symbol, direction)
            if key in seen:
                continue
            seen.add(key)
            signals.append({
                'symbol': opportunity.symbol,
                'direction': direction,
                'strategy_name': opportunity.strategy_name,
                'queued_shares': shares,
                'opportunity': asdict(opportunity),
            })

        saved = storage.save_pending_signals(signals)
        if not saved:
            logger.warning(
                "Could not persist %d off-hours entry signals — signals will "
                "not be queued for the next open", len(signals))
            return False

        logger.info(
            "⏳ Queued %d off-hours entry signal(s) for submission at the "
            "next market open: %s", len(signals),
            ", ".join(f"{s['symbol']}({s['direction']})" for s in signals))
        session_summary['entries_queued'] = (
            session_summary.get('entries_queued', 0) + len(signals))
        for sig in signals:
            self._record_order(
                session_summary, symbol=sig['symbol'],
                action=entry_action, shares=sig['queued_shares'],
                order_type='queued', strategy=sig['strategy_name'],
                reason='queued_for_next_open')
        return True

    @staticmethod
    def _signal_is_stale(queued_at: datetime, now: datetime,
                         max_sessions: int) -> bool:
        """True if more than ``max_sessions`` trading sessions have opened
        strictly after ``queued_at`` up to and including ``now``."""
        queued_utc = ensure_utc(queued_at)
        now_utc = ensure_utc(now)
        day = queued_utc.astimezone(US_EASTERN).date()
        end_day = now_utc.astimezone(US_EASTERN).date()
        opened = 0
        while day <= end_day:
            session = get_session(day)
            if session is not None:
                open_dt = US_EASTERN.localize(
                    datetime.combine(day, session[0]))
                if queued_utc < open_dt.astimezone(timezone.utc) <= now_utc:
                    opened += 1
                    if opened > max_sessions:
                        return True
            day += timedelta(days=1)
        return False

    def flush_queued_entries(self, as_of: Optional[datetime] = None) -> Dict[str, Any]:
        """Submit queued off-hours entries during regular trading hours.

        Called from the daily session and the bar-loop worker on the first RTH
        tick of the day. Each queued signal is re-priced from the live quote
        (SL/TP scaled to the new price), re-sized and re-checked by the normal
        entry flow. Submitted signals are marked 'submitted'; signals that
        failed submission or are stale are marked 'expired' so they are not
        retried indefinitely.

        Timing: nothing is submitted before QUEUED_ENTRY_START_DELAY_MINUTES
        after the open (Alpaca paper leaves market orders unrouted for 30s+ in
        the opening minute, which expired almost every queued RSI entry). An
        entry whose order fails (e.g. not filled in time) stays queued and is
        retried on later ticks until QUEUED_ENTRY_RETRY_MINUTES after the open;
        signals filtered out by sizing/limits are expired at once.

        Returns a summary mirroring the session-summary shape. ``done`` is
        False while the caller should call again later today (before the start
        delay, or with entries awaiting a retry).
        """
        summary: Dict[str, Any] = {
            'flushed': 0, 'submitted': 0, 'expired': 0, 'skipped_stale': 0,
            'retry_pending': 0, 'done': True,
        }
        if self.dry_run:
            return summary
        if not self.enforce_rth_entries:
            return summary
        if not is_regular_trading_hours(as_of):
            return summary

        minutes_open = self._minutes_since_open(as_of)
        start_delay = float(getattr(
            globalConfig, 'QUEUED_ENTRY_START_DELAY_MINUTES', 0) or 0)
        retry_window = float(getattr(
            globalConfig, 'QUEUED_ENTRY_RETRY_MINUTES', 0) or 0)
        if minutes_open is not None and minutes_open < start_delay:
            summary['done'] = False
            return summary

        signals = storage.load_pending_signals('queued')
        if not signals:
            return summary

        logger.info("⏳ Flushing %d queued off-hours signal(s) at market open",
                    len(signals))

        max_age_days = int(
            getattr(globalConfig, 'PENDING_SIGNAL_MAX_AGE_DAYS', 1))
        now = datetime.now(timezone.utc)
        stale_ids: List[int] = []
        live_signals: List[Dict[str, Any]] = []
        for sig in signals:
            queued_at = _parse_queued_at(sig.get('queued_at'))
            if queued_at is not None and self._signal_is_stale(
                    queued_at, now, max_age_days):
                stale_ids.append(sig['id'])
                summary['skipped_stale'] += 1
                logger.warning(
                    "Dropping stale queued signal %s (%s) — queued %s",
                    sig['symbol'], sig['direction'], queued_at)
                continue
            live_signals.append(sig)

        if stale_ids:
            storage.resolve_pending_signals(
                stale_ids, 'expired', reason='stale')
        live_signals = self._drop_disabled_strategies(live_signals, summary)

        flush_summary: Dict[str, Any] = {
            'timestamp': utc_now(),
            'opportunities_found': 0,
            'new_positions': 0,
            'orders_placed': 0,
            'positions_exited': 0,
            'errors': [],
            'dry_run': self.dry_run,
            'orders': [],
        }

        queued_pairs: List[Tuple[Dict[str, Any], TradingOpportunity]] = []
        for direction in ('long', 'short'):
            direction_signals = [
                s for s in live_signals if s.get('direction') == direction]
            if not direction_signals:
                continue
            opportunities: List[TradingOpportunity] = []
            for sig in direction_signals:
                opp = self._reconstruct_opportunity(sig)
                if opp is None:
                    storage.resolve_pending_signals(
                        [sig['id']], 'expired', reason='no_live_price')
                    summary['expired'] += 1
                    continue
                opportunities.append(opp)
                queued_pairs.append((sig, opp))
            if not opportunities:
                continue
            flush_summary['opportunities_found'] += len(opportunities)
            if direction == 'long':
                self._execute_purchases(flush_summary, opportunities)
            else:
                self._execute_shorts(flush_summary, opportunities)

        # Resolve queue rows from the outcome: a signal is 'submitted' when an
        # order event was recorded for it during the flush. One whose order
        # FAILED stays queued for a retry on a later tick while the retry
        # window is open; anything else (filtered out by sizing/limits, or
        # failed after the window) is expired.
        submitted_symbols = {
            o['symbol'] for o in flush_summary.get('orders', [])
            if o.get('type') == 'entry'
        }
        failed_symbols = set(flush_summary.get('failed_symbols', []))
        can_retry = minutes_open is not None and minutes_open < retry_window
        submitted_ids: List[int] = []
        expired_ids: List[int] = []
        for sig, _opp in queued_pairs:
            if sig['symbol'] in submitted_symbols:
                submitted_ids.append(sig['id'])
                summary['submitted'] += 1
            elif sig['symbol'] in failed_symbols and can_retry:
                summary['retry_pending'] += 1
                logger.warning(
                    "⏳ Queued entry %s failed — keeping it queued for a "
                    "retry (until %.0f min after the open)",
                    sig['symbol'], retry_window)
            else:
                expired_ids.append(sig['id'])
                summary['expired'] += 1
        if summary['retry_pending']:
            summary['done'] = False
        if submitted_ids:
            storage.resolve_pending_signals(
                submitted_ids, 'submitted', reason='flushed_at_open')
        if expired_ids:
            storage.resolve_pending_signals(
                expired_ids, 'expired', reason='flush_failed')

        summary['flushed'] = len(signals)
        logger.info("⏳ Queue flush complete: %s", summary)
        return summary

    @staticmethod
    def _drop_disabled_strategies(signals: List[Dict[str, Any]],
                                  summary: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Expire entries queued by a strategy that has since been switched off."""
        enabled = getattr(globalConfig, 'STRATEGIES_ENABLED', None)
        if not isinstance(enabled, (list, tuple)):
            return signals
        keep = []
        for sig in signals:
            name = sig.get('strategy_name') or (
                sig.get('opportunity') or {}).get('strategy_name')
            if name is None or name in enabled:
                keep.append(sig)
                continue
            storage.resolve_pending_signals(
                [sig['id']], 'expired', reason='strategy_disabled')
            summary['expired'] += 1
            logger.warning("Dropping queued signal %s: strategy '%s' is no "
                           "longer enabled", sig['symbol'], name)
        return keep

    @staticmethod
    def _minutes_since_open(as_of: Optional[datetime] = None) -> Optional[float]:
        """Minutes since today's regular-session open (ET), or None."""
        from utils.calendar import to_eastern  # pylint: disable=import-outside-toplevel
        now_et = to_eastern(as_of)
        session = get_session(now_et.date())
        if session is None:
            return None
        open_dt = now_et.replace(hour=session[0].hour, minute=session[0].minute,
                                 second=0, microsecond=0)
        return (now_et - open_dt).total_seconds() / 60.0

    def _reconstruct_opportunity(
        self, sig: Dict[str, Any]
    ) -> Optional[TradingOpportunity]:
        """Rebuild a queued TradingOpportunity with a fresh entry price."""
        data = sig.get('opportunity') or {}
        try:
            opp = TradingOpportunity(**{
                k: v for k, v in data.items()
                if k in _OPPORTUNITY_FIELDS
            })
        except (TypeError, ValueError) as e:
            logger.error(
                "Cannot reconstruct queued opportunity for %s: %s",
                sig.get('symbol'), e)
            return None

        # Force a fresh quote: a cached close from the previous evening must
        # not be used to re-price an open-time entry.
        self._ohlcv_cache.pop(opp.symbol, None)
        self._ohlcv_meta.pop(opp.symbol, None)
        current_price = self._get_current_price(opp.symbol)
        if current_price is None:
            logger.warning(
                "No live price for queued signal %s — expiring", opp.symbol)
            return None

        new_price = round(float(current_price), 2)
        if new_price > 0 and opp.entry_price > 0:
            scale = new_price / opp.entry_price
        else:
            scale = 1.0
        opp.entry_price = new_price
        if opp.stop_loss_price is not None:
            opp.stop_loss_price = round(opp.stop_loss_price * scale, 2)
        if opp.take_profit_price is not None:
            opp.take_profit_price = round(opp.take_profit_price * scale, 2)
        return opp

    def identify_and_execute_shorts(self, session_summary: Dict[str, Any], backtest_results: List[BacktestResult]) -> Dict[str, Any]:
        """
        Identify new short-selling opportunities and place orders.

        Args:
            session_summary: Dictionary to store session summary
            backtest_results: List of backtest results

        Returns:
            Updated session summary with new short opportunities and orders placed
        """
        # Identify short-selling opportunities
        short_opportunities = self.identify_shorting_opportunities(
            backtest_results)
        logger.info("Found %d short-selling opportunities",
                    len(short_opportunities))
        return self._execute_shorts(session_summary, short_opportunities)

    def _record_order_failure(self, session_summary: Dict[str, Any],
                              symbol: str) -> None:
        """Surface the most recent order failure into the session summary.

        Without this an order rejection (e.g. non-shortable asset or
        insufficient buying power) appeared only in the log while the dashboard
        reported a clean run with ``errors: []``.
        """
        detail = self._last_order_error or f"order for {symbol} was rejected"
        session_summary.setdefault('errors', []).append(detail)
        session_summary.setdefault('failed_symbols', []).append(symbol)
        logger.warning("Order failure recorded: %s", detail)

    def _record_order(self, session_summary: Dict[str, Any], *, symbol: str,
                      action: str, shares=None, price=None, order_type: str = "entry",
                      strategy: Optional[str] = None, reason: Optional[str] = None) -> None:
        """Append a structured order event for dashboard feedback.

        Centralises the shape of the ``orders`` list so the frontend can render
        "what orders were placed this session" consistently.

        Args:
            session_summary: The running session summary (mutated in place).
            symbol: Ticker.
            action: Human-readable action label (``BUY``, ``SHORT``, ``OCO``,
                ``CLOSE``, ``COVER``, ``SELL``).
            shares: Quantity (None when not applicable).
            price: Fill/limit/stop reference price (None when not applicable).
            order_type: ``entry``, ``oco``, or ``exit``.
            strategy: Owning strategy registry key, if known.
            reason: Exit/order reason, if applicable (e.g. ``max_hold_days``).
        """
        session_summary.setdefault('orders', []).append({
            'symbol': symbol,
            'action': action,
            'shares': shares,
            'price': price,
            'type': order_type,
            'strategy': strategy,
            'reason': reason,
            'timestamp': utc_now().isoformat(),
        })

    def execute_trading_session(self, backtest_results: List[BacktestResult]) -> Dict[str, Any]:
        """
        Execute a complete trading session.

        Args:
            backtest_results: Results from strategy backtesting

        Returns:
            Dictionary with session summary
        """
        session_summary = {
            'timestamp': utc_now(),
            'opportunities_found': 0,
            'new_positions': 0,
            'orders_placed': 0,
            'positions_exited': 0,
            'errors': [],
            'dry_run': self.dry_run,
            # Structured per-order events for dashboard feedback.
            'orders': [],
        }

        try:
            logger.info("Starting trading session...")
            self.resolve_unsettled_entries()
            # Submit any entries queued during off-hours cycles before
            # processing this session's own opportunities.
            if self.enforce_rth_entries:
                self.flush_queued_entries()
            # Begin a new persistence session so every save this session (the
            # immediate save on each open plus the end-of-session save) upserts
            # into one snapshot.
            self._positions_manager.begin_session()
            # Refresh positions once at the beginning of the session
            try:
                positions = self._positions_manager.get_and_reconcile_positions()
            except PositionsFetchError as e:
                # Broker positions unknown: fail closed for entries, leave
                # existing exits/orders untouched, and persist nothing.
                error_msg = "Broker positions unavailable — skipping session: %s" % e
                logger.error(error_msg)
                session_summary['errors'].append(error_msg)
                session_summary['aborted'] = error_msg
                return session_summary

            # Best-effort: replace estimated exits in closed_trades with the
            # broker's confirmed fills (each symbol checked once per process).
            if not self.dry_run:
                try:
                    self._positions_manager.repair_estimated_exits()
                except Exception as e:  # pylint: disable=broad-exception-caught
                    logger.warning("Closed-trade exit repair failed: %s", e)

            if not positions:
                logger.info("No current positions found")
            else:
                # filter for only open positions
                open_positions = [
                    pos for pos in positions if not pos.closed]
                if self._market_closed_for_exits():
                    logger.info(
                        "Market closed — exits and stop/take-profit updates "
                        "for %d position(s) run after the next open",
                        len(open_positions))
                else:
                    self.update_portfolio_orders(
                        session_summary, open_positions)
                    logger.info(
                        "Updated existing (open) positions with new stop loss and take profit orders")

            # Identify new buying opportunities
            if not backtest_results:
                logger.warning(
                    "No backtest results available - cannot identify buying opportunities")
            else:
                self.identify_purchases(session_summary, backtest_results)

                # Identify short-selling opportunities (when enabled)
                if globalConfig.ENABLE_SHORT_SELLING:
                    logger.info(
                        "📉 Short selling enabled — checking for short opportunities...")
                    self.identify_and_execute_shorts(
                        session_summary, backtest_results)

            # save updated positions to storage (always persist so that
            # positions reconciled from the broker are not lost on cycles with
            # no new backtest results).
            if not self.dry_run:
                self._positions_manager.persist_positions()
            else:
                logger.info(
                    "Dry run mode: Skipping positions save to storage")

            logger.info("Trading session complete: %s", session_summary)

        except Exception as e:
            error_msg = "Error in trading session (Partial execution to positions): %s" % e
            logger.error(error_msg)
            # save updated positions to storage
            if not self.dry_run:
                self._positions_manager.persist_positions()
            else:
                logger.info(
                    "Dry run mode: Skipping positions save to storage")
            session_summary['errors'].append(error_msg)
            session_summary['aborted'] = error_msg

        # Refresh persisted order statuses from the broker (best-effort).
        self._refresh_order_statuses()

        return session_summary

    def _refresh_order_statuses(self) -> None:
        """Reconcile persisted (non-terminal) orders with the broker.

        Reads non-terminal orders from the ledger and upserts their current
        status, broker order id, and stop/limit prices from Alpaca.  Prices are
        included because the broker may re-price or re-id an order, and the
        ledger previously drifted from Alpaca whenever that happened (the old
        implementation refreshed ``status`` only).
        """
        try:
            open_orders = storage.get_open_orders_stored()
            if not open_orders:
                return
            cids = [o.client_order_id for o in open_orders if o.client_order_id]
            if not cids:
                return

            details_fn = getattr(data_provider, 'get_order_details_map', None)
            if details_fn is not None:
                details = details_fn(cids)
            else:
                # Fallback for providers without the richer lookup.
                status_map = data_provider.get_order_status_map(cids)
                details = {c: {'status': s} for c, s in status_map.items()}

            updated = []
            for o in open_orders:
                info = details.get(o.client_order_id) or {}
                new_status = info.get('status')
                new_order_id = info.get('order_id')
                new_stop = info.get('stop_price')
                new_limit = info.get('limit_price')

                changed = False
                if new_status and new_status != o.status:
                    o.status = new_status
                    changed = True
                if (new_order_id is not None
                        and str(new_order_id) != str(o.order_id or '')):
                    o.order_id = str(new_order_id)
                    changed = True
                if new_stop is not None and new_stop != o.stop_price:
                    o.stop_price = new_stop
                    changed = True
                if new_limit is not None and new_limit != o.limit_price:
                    o.limit_price = new_limit
                    changed = True

                if changed:
                    updated.append(o)

            if updated:
                storage.save_orders(updated)
                logger.info(
                    "Reconciled %d order(s) with Alpaca", len(updated))
        except Exception as e:
            logger.error("Error refreshing order statuses: %s", e)

    def _get_broker_order_by_client_id(self, client_order_id: str):
        """Fetch an order by client_order_id via the engine's client.

        Returns the order object, or None when not found (404) or on any
        lookup failure.
        """
        if self.trading_client is None or not client_order_id:
            return None
        try:
            return self.trading_client.get_order_by_client_id(client_order_id)
        except Exception:  # pylint: disable=broad-exception-caught
            return None

    def _make_unique_client_order_id(
        self, base: str, max_attempts: int = 20
    ) -> str:
        """Return a client_order_id not already present at the broker."""
        if self._get_broker_order_by_client_id(base) is None:
            return base
        for i in range(1, max_attempts + 1):
            candidate = f"{base}-{i}"
            if self._get_broker_order_by_client_id(candidate) is None:
                return candidate
        logger.warning(
            "Could not find a free client_order_id after %d attempts; "
            "returning base '%s'", max_attempts, base,
        )
        return base

    # Cached OHLCV older than this is refetched (the bar loop runs all day).
    OHLCV_CACHE_TTL_SECONDS = 300.0

    def _clear_ohlcv_cache(self) -> None:
        """Clear the per-cycle OHLCV cache. Call at the start of each run cycle."""
        self._ohlcv_cache.clear()
        self._ohlcv_meta.clear()

    def _fetch_ohlcv_once(self, symbol: str, min_lookback_days: int) -> pd.DataFrame:
        """Fetch OHLCV data for a symbol, caching per cycle.

        Multiple methods (_get_current_price, _get_rsi_with_previous,
        _compute_rsi_take_profit) previously made independent API calls
        for the same symbol.  This cache eliminates those redundant fetches.

        Args:
            symbol: Stock symbol
            min_lookback_days: Minimum calendar days of data needed

        Returns:
            DataFrame with OHLCV data (may be empty on failure)
        """
        end_date = datetime.now() - timedelta(minutes=20)
        start_date = end_date - timedelta(days=max(min_lookback_days, 14))

        cached = self._ohlcv_cache.get(symbol)
        meta = self._ohlcv_meta.get(symbol)
        if cached is not None and len(cached) >= 3 and meta is not None:
            cached_start, fetched_at = meta
            fresh = (time.monotonic() - fetched_at) < self.OHLCV_CACHE_TTL_SECONDS
            # 1-day slack: `start_date` drifts forward with the clock.
            covers = cached_start <= start_date + timedelta(days=1)
            if fresh and covers:
                return cached

        try:
            data = data_provider.get_single_stock_bars(
                symbol, start_date, end_date)
            if not data.empty:
                self._ohlcv_cache[symbol] = data
                self._ohlcv_meta[symbol] = (start_date, time.monotonic())
            return data
        except Exception as e:
            logger.error("Error fetching OHLCV for %s: %s", symbol, e)
            return pd.DataFrame()

    def _get_rsi_with_previous(self, symbol: str, period: int) -> Tuple[Optional[float], Optional[float]]:
        """
        Get current and previous RSI values for cross-detection.

        Returns:
            Tuple of (current_rsi, previous_rsi). Either may be None if unavailable.
        """
        try:
            data = self._fetch_ohlcv_once(symbol, period * 3)

            if data.empty or len(data) < period + 1:
                return None, None

            rsi = TechnicalIndicators.calculate_rsi(data, period)
            if rsi.empty or len(rsi) < 2:
                return None, None

            return float(rsi.iloc[-1]), float(rsi.iloc[-2])

        except Exception as e:
            logger.error(
                "Error getting RSI with previous for %s: %s", symbol, e)
            return None, None

    def _get_current_price(self, symbol: str) -> Optional[float]:
        """Get current price for a symbol."""
        try:
            data = self._fetch_ohlcv_once(symbol, 7)

            if data.empty:
                return None

            # Get the most recent close price available
            return data['close'].iloc[-1]

        except Exception as e:
            logger.error("Error getting current price for %s: %s", symbol, e)
            return None

    def _compute_rsi_target_price(self, symbol: str, rsi_target: int, rsi_period: int, entry_price: float, direction: str) -> float:
        """
        Compute RSI-implied target price for backtest/live parity.

        For longs (direction="long"): target must be ABOVE entry; fallback = entry * (1 + PCT).
        For shorts (direction="short"): target must be BELOW entry; fallback = entry * (1 - PCT).

        Args:
            symbol: Stock symbol
            rsi_target: Target RSI threshold (rsi_upper for longs, rsi_lower for shorts)
            rsi_period: RSI calculation period
            entry_price: Current entry price (used as fallback basis)
            direction: "long" or "short"

        Returns:
            Target price (rounded to 2 decimal places)
        """
        is_long = direction == "long"
        label = "take-profit" if is_long else "cover"
        fallback_mult = 1 + globalConfig.TAKE_PROFIT_PCT if is_long else 1 - \
            globalConfig.TAKE_PROFIT_PCT
        validation_ok = (lambda tp: tp > entry_price) if is_long else (
            lambda tp: tp < entry_price)
        fallback_label = f"fixed {globalConfig.TAKE_PROFIT_PCT * 100:.1f}%" + (
            " take-profit" if is_long else " below entry")

        try:
            data = self._fetch_ohlcv_once(symbol, rsi_period * 3)

            if data.empty or len(data) < rsi_period + 1:
                logger.warning(
                    "Insufficient data for RSI %s calculation for %s. Falling back to %s.",
                    label, symbol, fallback_label
                )
                return round(entry_price * fallback_mult, 2)

            target_price = RSIStrategy.calculate_price_for_target_rsi(
                data, rsi_target, rsi_period
            )

            if target_price is None or not validation_ok(target_price):
                logger.info(
                    "RSI-implied %s for %s (target RSI=%d) invalid vs entry. Falling back to %s.",
                    label, symbol, rsi_target, fallback_label
                )
                return round(entry_price * fallback_mult, 2)

            logger.info(
                "RSI-implied %s for %s: $%.2f (RSI target: %d, entry: $%.2f)",
                label, symbol, target_price, rsi_target, entry_price
            )
            return round(target_price, 2)

        except Exception as e:
            logger.error(
                "Error computing RSI %s for %s: %s. Falling back to fixed percentage.",
                label, symbol, e
            )
            return round(entry_price * fallback_mult, 2)

    def _compute_rsi_take_profit(self, symbol: str, rsi_upper: int, rsi_period: int, entry_price: float) -> float:
        """RSI-implied take-profit for long positions (entry → target above entry)."""
        return self._compute_rsi_target_price(symbol, rsi_upper, rsi_period, entry_price, "long")

    def _compute_rsi_cover_price(self, symbol: str, rsi_lower: int, rsi_period: int, entry_price: float) -> float:
        """RSI-implied cover price for short positions (entry → target below entry)."""
        return self._compute_rsi_target_price(symbol, rsi_lower, rsi_period, entry_price, "short")
