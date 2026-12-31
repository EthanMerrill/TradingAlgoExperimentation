"""
Bar-loop engine for intraday strategies (Phase D of MULTI_STRATEGY_PLAN.md).

Strategies with ``execution_style == "bar_loop"`` (e.g. RVOL-ORB) are not
traded by the daily session engine. Instead, this engine evaluates them on a
schedule during regular trading hours (RTH) using fresh intraday bars, places
day-TIF bracket entries, and force-closes intraday positions at session end.

Reuses TradingEngine for order placement/sizing and PositionsManager for state,
so dry-run and position tagging behave identically to the daily path.
"""
import logging
from datetime import datetime, time as dtime, timedelta
from typing import Any, Dict, List, Optional

from config import globalConfig  # type: ignore
from data_provider import data_provider
from strategies.base import Strategy, StrategyContext
from strategies.registry import get_strategy
from utils.calendar import is_regular_trading_hours, is_session_ended, to_eastern  # type: ignore
from utils.datetime_ import get_session  # type: ignore

logger = logging.getLogger(__name__)


class BarLoopEngine:
    """Evaluates bar_loop strategies during RTH and manages intraday exits."""

    def __init__(self, trading_engine, positions_manager):
        self.trading_engine = trading_engine
        self.positions_manager = positions_manager
        self.dry_run = False
        # Reuse strategy instances across cycles so per-session state (e.g. a
        # strategy's once-per-day signal dedupe) survives. Re-instantiating
        # each cycle would reset that state and re-emit the same signals on
        # every 60s poll.
        self._strategy_cache: Dict[str, Strategy] = {}

    def set_dry_run_mode(self, dry_run: bool) -> None:
        """Enable/disable dry run (no real orders, no persistence)."""
        self.dry_run = dry_run

    # ------------------------------------------------------------------
    # Strategy discovery
    # ------------------------------------------------------------------

    def enabled_bar_loop_strategies(self) -> List[Strategy]:
        """Registered bar_loop strategies enabled in config, instantiated.

        Instances are cached and reused across calls (see ``_strategy_cache``)
        so per-session dedupe state is not lost between intraday cycles.
        """
        strategies: List[Strategy] = []
        for name in (getattr(globalConfig, "STRATEGIES_ENABLED", None) or []):
            try:
                cls = get_strategy(name)
            except ValueError:
                logger.warning(
                    "Bar loop: unknown strategy '%s' in config — skipping", name)
                continue
            if getattr(cls, "execution_style", "session") != "bar_loop":
                continue
            strategy = self._strategy_cache.get(name)
            if strategy is None:
                try:
                    strategy = cls.create()
                except Exception as e:  # pylint: disable=broad-exception-caught
                    logger.error(
                        "Bar loop: failed to instantiate '%s': %s", name, e)
                    continue
                self._strategy_cache[name] = strategy
            strategies.append(strategy)
        return strategies

    def has_open_intraday_positions(self) -> bool:
        """True if any open position is flagged intraday."""
        for pos in (self.positions_manager.positions or []):
            if not getattr(pos, "closed", False) and getattr(pos, "intraday", False):
                return True
        return False

    # ------------------------------------------------------------------
    # Timing
    # ------------------------------------------------------------------

    def is_rth(self, as_of: Optional[datetime] = None) -> bool:
        """True during regular trading hours (Mon–Fri, 9:30–16:00 ET)."""
        return is_regular_trading_hours(as_of)

    def session_ended(self, as_of: Optional[datetime] = None) -> bool:
        """True when RTH has ended for the day (weekday after 16:00 ET)."""
        return is_session_ended(as_of)

    def intraday_exit_due(self, as_of: Optional[datetime] = None) -> bool:
        """True during RTH once the configurable pre-close exit cutoff passes.

        Cutoff is ``INTRADAY_EXIT_TIME`` (HH:MM ET, default 15:55). A DAY market
        order placed after 16:00 would not execute until the next open, so
        intraday positions must be closed *before* the bell.

        On early-close days (e.g. 13:00 ET) the cutoff is pulled forward to
        ``INTRADAY_EXIT_LEAD_MINUTES`` (default 5) before the actual close, so
        the configured 15:55 never lands after the bell.
        """
        if not self.is_rth(as_of):
            return False
        raw = str(getattr(globalConfig, "INTRADAY_EXIT_TIME", "15:55") or "15:55")
        try:
            hh, mm = raw.split(":")
            cutoff = dtime(int(hh), int(mm))
        except (ValueError, TypeError):
            logger.warning(
                "Invalid INTRADAY_EXIT_TIME %r - using 15:55", raw)
            cutoff = dtime(15, 55)

        now_et = to_eastern(as_of)
        session = get_session(now_et.date())
        if session is not None:
            lead = int(getattr(globalConfig, "INTRADAY_EXIT_LEAD_MINUTES", 5) or 5)
            close_dt = datetime.combine(now_et.date(), session[1])
            latest = (close_dt - timedelta(minutes=lead)).time()
            cutoff = min(cutoff, latest)
        return now_et.time() >= cutoff

    # ------------------------------------------------------------------
    # Entry cycle
    # ------------------------------------------------------------------

    def run_intraday_cycle(self, backtest_results: List[Any], as_of: Optional[datetime] = None) -> Dict[str, Any]:
        """Evaluate each enabled bar_loop strategy and place entry orders.

        Bar-loop strategies compute their live signals from fresh market data
        rather than from the nightly backtest, so each enabled strategy is
        evaluated even when the backtest produced no (profitable) results for
        it. Any matching backtest results are still passed through as context.

        Args:
            backtest_results: Backtest results for the current cycle (grouped by
                strategy_name; each bar_loop strategy receives its own subset,
                which may be empty).
            as_of: Evaluation timestamp (defaults to now).

        Returns:
            Summary dict mirroring the daily session summary shape.
        """
        summary: Dict[str, Any] = {
            'timestamp': as_of or datetime.now(),
            'signals': 0,
            'new_positions': 0,
            'orders_placed': 0,
            'positions_exited': 0,
            'errors': [],
            'dry_run': self.dry_run,
        }
        strategies = self.enabled_bar_loop_strategies()
        if not strategies:
            logger.debug("📈 Intraday cycle: no enabled bar_loop strategies")
            return summary

        for strategy in strategies:
            results = [
                r for r in (backtest_results or [])
                if getattr(r, "strategy_name", None) == strategy.name
            ]
            if not results:
                logger.debug(
                    "📈 Intraday cycle: no backtest results for '%s' — "
                    "evaluating live signals anyway", strategy.name)

            ctx = StrategyContext(
                data_provider=data_provider,
                positions_manager=self.positions_manager,
                config=globalConfig,
                as_of=as_of or datetime.now(),
                ohlcv_cache=self.trading_engine._ohlcv_cache,
                strategy_results=results,
            )
            try:
                signals = strategy.evaluate_live_signals(ctx) or []
            except Exception as e:  # pylint: disable=broad-exception-caught
                logger.error(
                    "📈 Bar-loop signal error for '%s': %s", strategy.name, e)
                summary['errors'].append(
                    f"{strategy.name}: signal error: {e}")
                continue

            long_opps = self.trading_engine._signals_to_opportunities(
                signals, "long", strategy.name)
            short_opps = (
                self.trading_engine._signals_to_opportunities(
                    signals, "short", strategy.name)
                if globalConfig.ENABLE_SHORT_SELLING else []
            )
            summary['signals'] += len(long_opps) + len(short_opps)

            if long_opps:
                self.trading_engine._execute_purchases(summary, long_opps)
            if short_opps:
                self.trading_engine._execute_shorts(summary, short_opps)

            logger.info(
                "📈 %s: %d long + %d short signals",
                strategy.name, len(long_opps), len(short_opps))

        return summary

    # ------------------------------------------------------------------
    # Session-close exits
    # ------------------------------------------------------------------

    def close_intraday_positions(self, as_of: Optional[datetime] = None) -> Dict[str, Any]:
        """Force-close all open intraday positions (called at session end).

        Returns:
            Summary dict with positions_exited / errors.
        """
        summary: Dict[str, Any] = {
            'positions_exited': 0, 'failed': 0, 'errors': [],
            'failed_symbols': []}
        positions = list(self.positions_manager.positions or [])
        for pos in positions:
            if getattr(pos, "closed", False) or not getattr(pos, "intraday", False):
                continue
            try:
                # The GTC OCO protective order reserves the shares; the broker
                # rejects a market close (40310000) until it is cancelled.
                self.trading_engine._release_shares_for_exit(
                    pos.symbol, abs(pos.quantity))
                # Places the market close, waits for the fill, and records the
                # exit (incl. the real fill price) in one step.
                placed = self.trading_engine.close_position_at_market(
                    pos, "intraday_session_close")
            except Exception as e:  # pylint: disable=broad-exception-caught
                placed = False
                logger.error(
                    "🕓 Failed to close intraday %s: %s", pos.symbol, e)
                summary['errors'].append(f"{pos.symbol}: {e}")
            if placed:
                summary['positions_exited'] += 1
            else:
                summary['failed'] += 1
                summary['failed_symbols'].append(pos.symbol)
                logger.error(
                    "🕓 Failed to close intraday position %s", pos.symbol)

        if not self.dry_run and summary['positions_exited']:
            try:
                self.positions_manager.persist_positions()
            except Exception as e:  # pylint: disable=broad-exception-caught
                logger.error(
                    "🕓 Failed to persist positions after intraday close: %s", e)
                summary['errors'].append(f"persist: {e}")

        logger.info("🕓 Intraday session close complete: %s", summary)
        return summary
