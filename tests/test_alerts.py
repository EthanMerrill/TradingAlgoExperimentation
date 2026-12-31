"""Failure alerts: what counts as a problem, and what the person is told."""
import asyncio
import json
import unittest
import urllib.error
from datetime import datetime, timedelta, timezone
from functools import partial
from unittest.mock import AsyncMock, Mock, patch

import alerts
import main
import workers
from alerts import AlertLoop, AlertMonitor, Notifier, build_request
from utils.calendar import US_EASTERN

OK = {'status': 'success', 'trading_summary': {'errors': []}}


def _et(*args) -> datetime:
    return US_EASTERN.localize(datetime(*args)).astimezone(timezone.utc)


class _Case(unittest.TestCase):
    """A monitor on a fake clock, and the titles of the messages it causes."""

    schedule = "20:00"

    def setUp(self):
        self.clock = _et(2026, 9, 1, 12, 0)     # a Tuesday
        self.halt = None
        self.sent = []
        self.down = False
        self.monitor = AlertMonitor(
            lambda: self.halt, partial(workers.next_run_at, self.schedule),
            now=lambda: self.clock)
        self.notifier = Notifier(self._send, 'dev')

    def _send(self, title, body):
        if self.down:
            raise urllib.error.URLError('down')
        self.sent.append((title, body))

    def at(self, *when):
        self.clock = _et(*when)
        return self.check()

    def after(self, **delta):
        self.clock += timedelta(**delta)
        return self.check()

    def check(self):
        """Titles sent by one check."""
        self.sent.clear()
        self.notifier.update(self.monitor.issues(), self.clock)
        return [title for title, _ in self.sent]


class TestHalt(_Case):
    def test_told_once_then_daily_then_when_it_ends(self):
        self.halt = "max drawdown halt: equity $1.00 is 16% below"
        self.assertEqual(self.check(), ["[dev] Trading halted: no new buys"])
        self.assertIn("16% below", self.sent[0][1])
        self.halt = "max drawdown halt: equity $0.99 is 17% below"
        self.assertEqual(self.after(minutes=10), [])
        self.monitor.cycle_started()            # keeps the cycle check quiet
        self.assertEqual(self.after(hours=2), [])
        self.monitor.cycle_started()
        self.clock += timedelta(hours=21)
        self.monitor.cycle_started()
        self.assertEqual(self.after(hours=1),
                         ["[dev] Still: Trading halted: no new buys"])
        self.halt = None
        self.assertEqual(self.after(minutes=10),
                         ["[dev] Trading resumed: new buys are allowed again"])
        self.assertEqual(self.after(minutes=10), [])

    def test_a_different_halt_is_news(self):
        self.halt = "daily loss limit: x"
        self.check()
        self.halt = "account status: trading_blocked is true"
        self.assertEqual(len(self.after(minutes=10)), 1)

    def test_a_broker_hiccup_is_not_a_halt_but_an_outage_is(self):
        self.halt = "risk check unavailable (timeout) — failing closed"
        self.assertEqual(self.check(), [])
        self.assertEqual(self.after(minutes=10), [])
        self.assertEqual(len(self.after(minutes=5)), 1)

    def test_an_outage_does_not_end_a_halt(self):
        self.halt = "daily loss limit: x"
        self.check()
        self.halt = "risk check unavailable (timeout)"
        self.assertEqual(self.after(minutes=30), [])

    def test_an_undelivered_message_is_sent_again(self):
        self.halt = "daily loss limit: x"
        self.down = True
        self.assertFalse(
            self.notifier.update(self.monitor.issues(), self.clock))
        self.down = False
        self.assertEqual(len(self.after(minutes=1)), 1)


class TestExits(_Case):
    def test_a_retry_that_works_is_silent(self):
        self.monitor.exits_attempted('daily', ['BDX'])
        self.assertEqual(self.after(minutes=1), [])
        self.monitor.exits_attempted('daily', [])
        self.assertEqual(self.after(minutes=30), [])

    def test_told_when_it_keeps_failing_and_when_it_works(self):
        for _ in range(5):
            self.monitor.exits_attempted('daily', ['BDX'])
            self.assertEqual(self.check(), [])
            self.after(seconds=59)
        self.assertEqual(self.after(seconds=10),
                         ["[dev] Exit keeps failing: BDX"])
        self.monitor.exits_attempted('daily', ['BDX', 'VTRS'])
        self.assertEqual(self.after(minutes=1), [])
        self.assertEqual(self.after(minutes=5),
                         ["[dev] Exit keeps failing: BDX, VTRS"])
        self.monitor.exits_attempted('daily', ['BDX'])
        self.assertEqual(self.check(), [])
        self.monitor.exits_attempted('daily', [])
        self.assertEqual(self.check(),
                         ["[dev] Exits are going through again"])

    def test_one_source_does_not_clear_another(self):
        self.monitor.exits_attempted('daily', ['BDX'])
        self.monitor.exits_attempted('unfilled', [])
        self.assertEqual(len(self.after(minutes=6)), 1)

    def test_a_rebalance_that_gave_up_is_not_repeated_daily(self):
        self.monitor.exits_attempted(alerts.REBALANCE + 'etf', ['SPY'])
        self.monitor.rebalance_skipped('etf', 'why')
        self.assertEqual(len(self.after(minutes=6)), 2)
        self.monitor.exits_attempted('daily', [])
        self.monitor.cycle_started()
        self.assertEqual(self.after(minutes=60 * 2), [])


class TestCycle(_Case):
    def test_missed(self):
        self.assertEqual(self.at(2026, 9, 1, 20, 14), [])
        self.assertEqual(self.at(2026, 9, 1, 20, 16),
                         ["[dev] Daily trading cycle missed"])
        self.monitor.cycle_started()
        self.assertEqual(self.after(minutes=1), [], "not fixed yet")
        self.monitor.cycle_finished(OK)
        self.assertEqual(self.after(minutes=1),
                         ["[dev] Daily trading cycle completed"])

    def test_a_cycle_running_at_the_scheduled_time_counts(self):
        self.clock = _et(2026, 9, 1, 19, 30)
        self.monitor.cycle_started()
        self.assertEqual(self.at(2026, 9, 1, 20, 40), [])
        self.monitor.cycle_finished(OK)
        self.assertEqual(self.after(minutes=60), [])

    def test_a_dry_run_does_not_count(self):
        self.clock = _et(2026, 9, 1, 19, 59)
        self.monitor.cycle_started(dry_run=True)
        self.clock = _et(2026, 9, 1, 20, 5)
        self.monitor.cycle_finished({'status': 'error'}, dry_run=True)
        self.assertEqual(self.at(2026, 9, 1, 20, 16),
                         ["[dev] Daily trading cycle missed"])

    def test_closed_days_are_not_missed_and_settle_nothing(self):
        self.monitor.cycle_finished(OK)
        self.clock = _et(2026, 9, 4, 20, 1)     # Friday
        self.monitor.cycle_started()
        self.monitor.cycle_finished({'status': 'error', 'error': 'boom'})
        self.assertEqual(self.check(), ["[dev] Trading cycle failed"])
        self.assertEqual(self.sent[0][1], 'boom')
        self.monitor.cycle_finished({'status': 'market_closed'})
        self.assertEqual(self.at(2026, 9, 5, 19, 0), [])

    def test_quiet_on_a_holiday_weekend(self):
        self.clock = _et(2026, 9, 4, 20, 1)
        self.monitor.cycle_finished(OK)
        for day in (5, 6, 7):                   # Labor Day is the 7th
            self.assertEqual(self.at(2026, 9, day, 23, 0), [])
        self.assertEqual(len(self.at(2026, 9, 8, 23, 0)), 1)

    def test_a_run_due_before_the_app_started_is_not_missed(self):
        self.assertEqual(self.check(), [])

    def test_a_session_that_gave_up_is_a_failure(self):
        """The cycle still reports status 'success' in that case."""
        self.monitor.cycle_finished({
            'status': 'success',
            'trading_summary': {'aborted': 'Broker positions unavailable'}})
        self.assertEqual(self.check(), ["[dev] Trading cycle failed"])

    def test_stuck(self):
        self.monitor.cycle_started()
        self.assertEqual(self.after(hours=2, minutes=59), [])
        self.assertEqual(self.after(minutes=2),
                         ["[dev] Trading cycle is stuck"])


class TestWhatTheWorkersReport(_Case):
    """The bar loop and the triggered cycles feed the real monitor."""

    def _loop(self, **summary):
        engine = Mock()
        engine.unconfirmed_exit_symbols.return_value = []
        engine.manage_open_positions.return_value = {
            'attempted': True, 'exits_failed': [], 'errors': [],
            'done': False, **summary}
        with patch('workers.BarLoopEngine'):
            return workers.BarLoop(
                Mock(trading_engine=engine, alerts=self.monitor), {})

    def _tick(self, loop):
        loop._manage_exits(self.clock, '2026-09-01')

    def test_failing_exit(self):
        loop = self._loop(exits_failed=['BDX'])
        self._tick(loop)
        self.after(minutes=6)
        # Waiting for the next retry is not a success.
        loop.engine.manage_open_positions.return_value = {
            'attempted': False, 'exits_failed': [], 'done': False}
        self._tick(loop)
        self.notifier = Notifier(self._send, 'dev')
        self.assertEqual(self.check(), ["[dev] Exit keeps failing: BDX"])
        loop.engine.manage_open_positions.return_value = {
            'attempted': True, 'exits_failed': [], 'done': True}
        self._tick(loop)
        self.assertEqual(self.check(), ["[dev] Exits are going through again"])

    def test_positions_unavailable_or_a_crash_stop_every_exit(self):
        for loop in (self._loop(errors=['broker down']), self._loop()):
            if not loop.engine.manage_open_positions.return_value['errors']:
                loop.engine.manage_open_positions.side_effect = RuntimeError
                with self.assertRaises(RuntimeError):
                    self._tick(loop)
            else:
                self._tick(loop)
            self.assertEqual(list(self.monitor._exits['daily']),
                             ['all positions'])
            self.monitor.exits_attempted('daily', [])

    def test_close_order_that_does_not_fill(self):
        loop = self._loop(done=True)
        loop.engine.unconfirmed_exit_symbols.return_value = ['VTRS']
        self._tick(loop)
        self.assertEqual(self.after(minutes=6),
                         ["[dev] Exit keeps failing: VTRS"])

    def test_rebalance_exit_and_skipped_rebalance(self):
        algorithm = Mock(alerts=self.monitor)
        algorithm.trading_engine.execute_rebalance_plan.return_value = {
            'errors': ['SPY: exit failed (rotation)', 'QQQ: entry failed']}
        strategy = Mock(execution_style='portfolio')
        strategy.create.return_value = strategy
        done = {}
        with patch('workers.get_strategy', return_value=strategy), \
                patch('workers.rebalance_already_filled_today',
                      return_value=False), \
                patch.object(workers.globalConfig, 'STRATEGIES_ENABLED', ['etf']):
            workers.run_portfolio_rebalances(
                algorithm, _et(2026, 9, 1, 9, 40), done)
            self.assertEqual(self.after(minutes=6),
                             ["[dev] Exit keeps failing: SPY"])
            workers.run_portfolio_rebalances(
                algorithm, _et(2026, 9, 1, 12, 0), done)
            self.assertEqual(self.after(minutes=1),
                             ["[dev] Rebalance skipped: etf"])
            # A restart after the deadline never tried: nothing to report.
            self.monitor.rebalance_done('etf')
            workers.run_portfolio_rebalances(
                algorithm, _et(2026, 9, 1, 12, 0), {})
        self.assertEqual(self.monitor._rebalances, {})

    def test_triggered_cycle_that_crashes(self):
        algorithm = Mock(alerts=self.monitor)
        algorithm.run_full_cycle = AsyncMock(side_effect=RuntimeError('boom'))
        asyncio.run(workers._run_triggered_cycle(algorithm, {}))
        self.assertEqual(self.check(), ["[dev] Trading cycle failed"])
        self.assertEqual(self.sent[0][1], 'boom')


class TestStartup(unittest.TestCase):
    def _main(self, cycle, argv=()):
        """Run main() with alerts on; returns the messages sent."""
        sent = []
        with patch('sys.argv', ['main.py', *argv]), \
                patch.object(main.globalConfig, 'ALERT_URL', 'https://n.example/x'), \
                patch.object(main.globalConfig, 'KEEP_ALIVE', False), \
                patch('main.setup_logging'), patch('main.start_health_server'), \
                patch('main.alert_worker'), \
                patch('main.storage'), \
                patch('main.RiskGuard', return_value=Mock(
                    entry_block_reason=Mock(return_value=None))), \
                patch.object(main.TradingAlgorithm, 'run_full_cycle', cycle), \
                patch('alerts._open', lambda r: sent.append(r.get_header('Title'))):
            try:
                asyncio.run(main.main())
            except RuntimeError:
                pass
        return sent

    def test_a_crash_is_told_before_the_process_exits(self):
        crash = AsyncMock(side_effect=RuntimeError('boom'))
        self.assertEqual(self._main(crash), ["[dev] Trading cycle failed"])

    def test_a_good_start_and_a_dry_run_are_silent(self):
        self.assertEqual(self._main(AsyncMock(return_value=OK)), [])
        self.assertEqual(self._main(
            AsyncMock(side_effect=RuntimeError('boom')), ['--dry-run']), [])


class TestDelivery(unittest.TestCase):
    def test_formats(self):
        slack = build_request('https://hooks.slack.com/services/x', 'T', 'b')
        self.assertEqual(json.loads(slack.data), {'text': '*T*\nb'})
        discord = build_request(
            'https://discord.com/api/webhooks/x', 'T', 'b' * 3000)
        content = json.loads(discord.data)['content']
        self.assertTrue(content.startswith('**T**\nb'))
        self.assertEqual(len(content), 2000)
        ntfy = build_request('https://ntfy.example/x', 'T — é', 'b — é')
        self.assertEqual(ntfy.data.decode(), 'b — é')
        self.assertEqual(ntfy.get_header('Title'), 'T ? ?')

    def test_failures_never_log_the_address(self):
        def send(*_):
            raise urllib.error.URLError('https://secret.example/token')
        with self.assertLogs('alerts', 'ERROR') as logs:
            self.assertFalse(Notifier(send, 'dev').message('T', 'b'))
        self.assertNotIn('secret', ''.join(logs.output))

    def _loop(self, issues, opened):
        self.clock = _et(2026, 9, 1, 12, 0)
        loop = AlertLoop(Mock(issues=Mock(return_value=issues)),
                         'https://ntfy.example/x', 'https://beat.example/y',
                         'dev', now=lambda: self.clock)
        patcher = patch('alerts._open', opened)
        patcher.start()
        self.addCleanup(patcher.stop)
        return loop

    def test_heartbeat_waits_first_then_every_five_minutes(self):
        opened = Mock()
        loop = self._loop([], opened)
        for _ in range(11):
            loop.check()
            self.clock += timedelta(minutes=1)
        self.assertEqual(opened.call_args_list,
                         [unittest.mock.call('https://beat.example/y')] * 2)

    def test_no_heartbeat_while_alerts_cannot_be_delivered(self):
        issue = alerts.Issue('halt', 'T', 'b', frozenset('x'), 'r')
        opened = Mock(side_effect=urllib.error.URLError('down'))
        loop = self._loop([issue], opened)
        self.clock += timedelta(minutes=10)
        with self.assertLogs('alerts', 'ERROR'):
            loop.check()
        self.assertEqual(opened.call_count, 1)

    def test_check_never_raises(self):
        loop = self._loop([], Mock())
        loop._monitor.issues.side_effect = RuntimeError('boom')
        with self.assertLogs('alerts', 'ERROR'):
            loop.check()


if __name__ == '__main__':
    unittest.main()
