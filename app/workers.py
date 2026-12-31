"""Background work of the keep-alive process.

Three pieces run next to the dashboard:

* :func:`daily_scheduler` (thread) triggers one trading cycle per day.
* :func:`bar_loop_worker` (thread) ticks once a minute during market hours:
  exits, queued entries, portfolio rebalances, intraday strategies.
* :func:`run_triggered_cycles` (main loop) runs each triggered cycle.

They share one engine with the trading cycle and take its ``trading_lock``
before touching the broker.
"""
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Dict, Optional

from alerts import REBALANCE
from bar_engine import BarLoopEngine
from config import globalConfig
from data_provider import data_provider
from jobs import job_manager
from order import STRATEGY_ORDER_CODES, strategy_from_client_order_id
from strategies.base import StrategyContext
from strategies.registry import get_strategy
from utils.calendar import US_EASTERN, to_eastern

if TYPE_CHECKING:
    from main import TradingAlgorithm

logger = logging.getLogger(__name__)

TICK_SECONDS = 60

# How long the flat-at-close exit waits for a running cycle's lock.
CLOSE_LOCK_TIMEOUT_SECONDS = 300

# Portfolio rebalances are retried each RTH tick until this ET time (data
# not ready, broker hiccup); after it the session's rebalance is skipped.
PORTFOLIO_REBALANCE_DEADLINE = (12, 0)


# ---------------------------------------------------------------------------
# Daily scheduler
# ---------------------------------------------------------------------------

def next_run_at(schedule_time: str, now: datetime) -> datetime:
    """The first ``schedule_time`` (HH:MM Eastern) strictly after ``now``.

    Both datetimes are timezone-aware; the time stays on the Eastern wall
    clock across daylight-saving changes and whatever the host's timezone is.
    """
    hour, minute = map(int, schedule_time.split(':'))
    day = now.astimezone(US_EASTERN).date()
    while True:
        target = US_EASTERN.normalize(US_EASTERN.localize(
            datetime(day.year, day.month, day.day, hour, minute)))
        if target > now:
            return target
        day += timedelta(days=1)


def daily_scheduler(schedule_time: str, shared_state: Dict[str, Any]) -> None:
    """Trigger a trading cycle every day at ``schedule_time`` (HH:MM Eastern).

    The day's run is skipped when a cycle is already running at that moment.
    """
    logger.info(
        "⏰ Daily scheduler started — will trigger at %s ET each day", schedule_time)
    while True:
        try:
            now = datetime.now(timezone.utc)
            target = next_run_at(schedule_time, now)
            logger.info(
                "⏰ Next scheduled run: %s ET (in %.1f hours)",
                target.strftime('%Y-%m-%d %H:%M'),
                (target - now).total_seconds() / 3600)

            # Re-read the clock every minute instead of adding up sleeps, so a
            # suspended host or clock adjustment cannot shift the run.
            while (now := datetime.now(timezone.utc)) < target:
                time.sleep(min((target - now).total_seconds(), 60))
            _trigger_scheduled_cycle(shared_state)
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.error("Scheduler error: %s", e)
            time.sleep(60)  # back off on error


def _trigger_scheduled_cycle(shared_state: Dict[str, Any]) -> None:
    trigger = shared_state.get('trigger_event')
    if shared_state.get('cycle_running', False) or (
            trigger is not None and trigger.is_set()):
        # A trigger still pending carries the dashboard's flags and job id;
        # overwriting them would leave that job "running" forever.
        logger.info("⏰ Skipping scheduled trigger — a cycle is already running")
        return
    logger.info("⏰ Scheduled time reached — triggering daily cycle")
    shared_state['cycle_flags'] = {}
    if trigger is not None:
        trigger.set()


# ---------------------------------------------------------------------------
# Triggered cycles (keep-alive idle loop)
# ---------------------------------------------------------------------------

async def run_triggered_cycles(algorithm: 'TradingAlgorithm',
                               shared_state: Dict[str, Any]) -> None:
    """Run a cycle each time ``trigger_event`` is set. Never returns."""
    trigger = shared_state['trigger_event']
    while True:
        # Wake every 60s to keep the thread responsive to signals.
        if not trigger.wait(timeout=60):
            continue
        trigger.clear()
        shared_state['cycle_running'] = True
        await _run_triggered_cycle(algorithm, shared_state)


async def _run_triggered_cycle(algorithm: 'TradingAlgorithm',
                               shared_state: Dict[str, Any]) -> None:
    flags = shared_state.get('cycle_flags', {})
    job_id = flags.get('job_id')
    dry_run = bool(flags.get('dry_run', False))
    algorithm.alerts.cycle_started(dry_run)
    result: Dict[str, Any] = {'status': 'error', 'error': 'cycle interrupted'}
    logger.info(
        "🔄 Cycle triggered via API (flags=%s) — starting new run...", flags)
    try:
        if job_id:
            job_manager.mark_running(job_id)
        result = await algorithm.run_full_cycle(
            force_backtest=flags.get('force_backtest', False),
            dry_run=dry_run,
            test_mode=flags.get('test_mode', False),
            run_session_only=flags.get('run_session_only', False),
            progress_cb=(job_manager.make_progress_callback(job_id)
                         if job_id else None),
        )
        shared_state['last_result'] = result
        finish_cycle_job(job_id, result, backtest_count=result.get(
            'backtest_count', 0))
        logger.info("✅ Triggered cycle complete: %s", result.get('status'))
    except Exception as e:  # pylint: disable=broad-exception-caught
        logger.error("Triggered cycle failed: %s", e)
        result = {'status': 'error', 'error': str(e)}
        if job_id:
            job_manager.finish_job(job_id, False, error=str(e))
        shared_state['last_result'] = result
    finally:
        algorithm.alerts.cycle_finished(result, dry_run)
        shared_state['cycle_running'] = False
        shared_state['cycle_flags'] = {}


def finish_cycle_job(job_id: Optional[str], result: Dict[str, Any],
                     **summary: Any) -> None:
    """Close the dashboard job (if any) that a finished cycle belongs to."""
    if job_id:
        job_manager.finish_job(
            job_id, result.get('status') == 'success',
            result_summary={'status': result.get('status'), **summary},
            error=result.get('error'))


# ---------------------------------------------------------------------------
# Bar loop
# ---------------------------------------------------------------------------

def bar_loop_worker(algorithm: 'TradingAlgorithm',
                    shared_state: Dict[str, Any]) -> None:
    """Tick a :class:`BarLoop` once a minute. Never returns."""
    loop = BarLoop(algorithm, shared_state)
    logger.info("📈 Bar-loop worker started for intraday strategies")
    while True:
        try:
            time.sleep(TICK_SECONDS)
            loop.tick(datetime.now())
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.error("Bar-loop worker error: %s", e)
            time.sleep(TICK_SECONDS)


class BarLoop:
    """One tick of market-hours work, and what was already done today."""

    def __init__(self, algorithm: 'TradingAlgorithm',
                 shared_state: Dict[str, Any]) -> None:
        self.algorithm = algorithm
        self.shared_state = shared_state
        self.engine = algorithm.trading_engine
        self.bar_engine = BarLoopEngine(
            algorithm.trading_engine, algorithm.positions_manager)
        # ET dates on which each once-a-day step last completed.
        self.closed_on: Optional[str] = None
        self.flushed_on: Optional[str] = None
        self.exits_managed_on: Optional[str] = None
        self.rebalanced: Dict[str, str] = {}

    def tick(self, now: datetime) -> None:
        """Do whatever is due at ``now``, unless a cycle holds the lock."""
        today = to_eastern(now).date().isoformat()
        past_cutoff = self.bar_engine.intraday_exit_due(now)
        close_window = (
            (past_cutoff or self.bar_engine.session_ended(now))
            and self.bar_engine.has_open_intraday_positions()
            and self.closed_on != today)

        # Normal ticks skip when a cycle holds the lock (don't pile up);
        # the session-close exit must not be skipped, so it waits.
        lock = self.algorithm.trading_lock
        if close_window:
            acquired = lock.acquire(timeout=CLOSE_LOCK_TIMEOUT_SECONDS)
        else:
            acquired = lock.acquire(blocking=False)
        if not acquired:
            if close_window:
                logger.error(
                    "🕓 Could not acquire trading lock for intraday close "
                    "within %ds — will retry next tick",
                    CLOSE_LOCK_TIMEOUT_SECONDS)
            return
        try:
            self._work(now, today, past_cutoff, close_window)
        finally:
            lock.release()

    def _work(self, now: datetime, today: str, past_cutoff: bool,
              close_window: bool) -> None:
        # Process-level dry-run mode, never a dashboard cycle's.
        dry_run = bool(self.shared_state.get('dry_run', False))
        self.engine.set_dry_run_mode(dry_run)
        self.bar_engine.set_dry_run_mode(dry_run)

        # Resolve cancelled-but-unsettled entries (record/protect any fill)
        # before anything else touches the broker this tick.
        if not dry_run:
            self.engine.resolve_unsettled_entries()

        if self.bar_engine.is_rth(now):
            # Exits and stop refreshes first, so sales free cash and slots
            # before new entries.
            self._manage_exits(now, today)
            self._flush_queued_entries(now, today)
            # Weekly/periodic portfolio strategies trade at the open of their
            # rebalance session (decided on the prior close).
            run_portfolio_rebalances(self.algorithm, now, self.rebalanced)
            if close_window:
                # Flat-at-close: exit BEFORE the bell (a DAY market order
                # after 16:00 would sit until the next open).
                self._close_intraday(now, today)
            elif not past_cutoff:
                # No new intraday entries after the exit cutoff.
                summary = self.bar_engine.run_intraday_cycle(
                    self.algorithm.last_backtest_results, as_of=now)
                if summary.get('signals') or summary.get('orders_placed'):
                    logger.info("📈 Intraday cycle: %s", summary)
        elif close_window:
            # Post-close fallback (missed the pre-close window).
            logger.error(
                "🕓 Intraday positions still open AFTER the close — "
                "attempting fallback exit (DAY orders may not fill "
                "until the next open)")
            self._close_intraday(now, today)

    def _manage_exits(self, now: datetime, today: str) -> None:
        """Daily exits and stop refreshes, deferred here by the overnight
        cycle because cancels only settle once the market opens."""
        if (self.exits_managed_on == today
                and not self.engine.has_unconfirmed_exits()):
            return
        alerts = self.algorithm.alerts
        try:
            summary = self.engine.manage_open_positions(as_of=now)
        except Exception:
            alerts.exits_attempted('daily', ['all positions'])
            raise
        if summary.get('attempted'):
            failing = list(summary.get('exits_failed') or [])
            if summary.get('errors') and not summary.get('done', True):
                failing.append('all positions')   # they could not be loaded
            alerts.exits_attempted('daily', failing)
        alerts.exits_attempted(
            'unfilled', self.engine.unconfirmed_exit_symbols())
        if summary.get('orders_placed') or summary.get('positions_exited'):
            logger.info("🛡️ Exit management: %s", summary)
        if summary.get('done', True):
            self.exits_managed_on = today

    def _flush_queued_entries(self, now: datetime, today: str) -> None:
        """Submit entries queued by off-hours cycles.

        The flush waits a few minutes past the open and keeps failed entries
        queued for a retry, so it is called every tick until it reports done.
        """
        if self.flushed_on == today:
            return
        summary = self.engine.flush_queued_entries(as_of=now)
        if summary.get('flushed'):
            logger.info("⏳ Queued-entry flush: %s", summary)
        if summary.get('done', True):
            self.flushed_on = today

    def _close_intraday(self, now: datetime, today: str) -> None:
        """Close intraday positions; done for the day only if all succeeded."""
        summary = self.bar_engine.close_intraday_positions(as_of=now)
        logger.info("🕓 Intraday session close: %s", summary)
        self.algorithm.alerts.exits_attempted(
            'intraday', summary.get('failed_symbols') or [])
        if summary.get('failed') or summary.get('errors'):
            logger.error(
                "🕓 Intraday close incomplete (failed=%s) — will retry next tick",
                summary.get('failed'))
            return
        self.closed_on = today


# ---------------------------------------------------------------------------
# Portfolio rebalances
# ---------------------------------------------------------------------------

def rebalance_already_filled_today(name: str, now_et: datetime) -> bool:
    """True if Alpaca has a (partly) filled order placed today whose
    client_order_id carries ``name``'s strategy code (see order.py)."""
    if name not in STRATEGY_ORDER_CODES:
        return False
    start = now_et.replace(hour=0, minute=0, second=0, microsecond=0)
    coids = data_provider.get_filled_client_order_ids_since(start)
    if coids is None:
        return False
    return any(strategy_from_client_order_id(c) == name for c in coids)


def run_portfolio_rebalances(algorithm: 'TradingAlgorithm', now: datetime,
                             done: Dict[str, str]) -> None:
    """Run each enabled ``portfolio`` strategy's rebalance once per session.

    ``done`` maps strategy name -> ET date already handled (mutated). A plan
    that cannot be built (bars for the previous close not available yet) is
    retried on later ticks until PORTFOLIO_REBALANCE_DEADLINE.
    """
    now_et = to_eastern(now)
    today = now_et.date().isoformat()
    for name in (globalConfig.STRATEGIES_ENABLED or []):
        try:
            cls = get_strategy(name)
        except ValueError:
            continue
        if getattr(cls, "execution_style", "session") != "portfolio" or done.get(name) == today:
            continue
        strategy: Any = cls.create()
        if not strategy.is_rebalance_due(now):
            done[name] = today
            continue
        # First look this process takes at today's rebalance: if the broker
        # shows this strategy's entries already filled today, an earlier
        # process (before a restart/redeploy) ran it — don't run it twice.
        checked_key = f"_broker_checked:{name}"
        if done.get(checked_key) != today:
            done[checked_key] = today
            if rebalance_already_filled_today(name, now_et):
                logger.warning(
                    "🔁 %s: broker shows this strategy's entries filled today "
                    "— rebalance already ran before a restart; skipping it",
                    name)
                done[name] = today
                continue
        if (now_et.hour, now_et.minute) >= PORTFOLIO_REBALANCE_DEADLINE:
            logger.error("🔁 %s: rebalance not completed by %02d:%02d ET — skipped "
                         "this session", name, *PORTFOLIO_REBALANCE_DEADLINE)
            # After a restart this process may never have tried: the broker
            # shows no fills when an earlier run had nothing to trade.
            if done.get(f"_tried:{name}") == today:
                algorithm.alerts.rebalance_skipped(
                    name, "it kept failing until "
                    "{:02d}:{:02d} ET and is off until its next date".format(
                        *PORTFOLIO_REBALANCE_DEADLINE))
            done[name] = today
            continue
        done[f"_tried:{name}"] = today
        if _rebalance(algorithm, name, strategy, now):
            done[name] = today
            algorithm.alerts.rebalance_done(name)


def _rebalance(algorithm: 'TradingAlgorithm', name: str, strategy: Any,
               now: datetime) -> bool:
    """Plan and execute one rebalance; False means retry on the next tick."""
    engine = algorithm.trading_engine
    ctx = StrategyContext(
        data_provider=data_provider, positions_manager=algorithm.positions_manager,
        config=globalConfig, as_of=now, ohlcv_cache=engine._ohlcv_cache)  # pylint: disable=protected-access
    try:
        plan = strategy.rebalance_plan(ctx)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logger.error("🔁 %s: rebalance plan failed: %s — will retry", name, e)
        return False
    if plan is None:
        logger.warning("🔁 %s: no rebalance plan yet — will retry next tick", name)
        return False
    summary = engine.execute_rebalance_plan(plan)
    errors = summary.get('errors', [])
    exit_errors = [e for e in errors if 'exit failed' in e or 'unavailable' in e]
    algorithm.alerts.exits_attempted(
        REBALANCE + name, [e.split(':')[0] for e in exit_errors])
    if exit_errors:
        logger.error("🔁 %s: rebalance exits incomplete (%s) — will retry", name, exit_errors)
        return False
    # Failed buys (e.g. not filled in time at the open) are retried too: the
    # next tick re-plans from current holdings, so filled buys count toward
    # the slots and are never bought twice.
    entry_errors = [e for e in errors if 'entry failed' in e]
    if entry_errors:
        logger.error("🔁 %s: %d rebalance entr%s failed (%s) — will retry next tick",
                     name, len(entry_errors), "y" if len(entry_errors) == 1 else "ies",
                     entry_errors)
        return False
    return True
