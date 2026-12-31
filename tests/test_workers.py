"""Daily scheduler timing and API-triggered cycles."""
import threading
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, Mock, patch

import workers
from helpers import process_timezone
from jobs import JobManager
from utils.calendar import US_EASTERN


def _et(*args) -> datetime:
    return US_EASTERN.localize(datetime(*args))


class _StopLoop(BaseException):
    pass


class _FakeClock:
    """A clock that only advances when the code under test sleeps."""

    def __init__(self, now: datetime, until: datetime) -> None:
        self.current = now.astimezone(timezone.utc)
        self.until = until

    def now(self, tz=None):
        # Same contract as datetime.now(): naive means process-local.
        return self.current.astimezone(tz) if tz else \
            self.current.astimezone().replace(tzinfo=None)

    def sleep(self, seconds: float) -> None:
        self.current += timedelta(seconds=seconds)
        if self.current > self.until:
            raise _StopLoop()


def _scheduled_runs(schedule_time, start, until, shared_state=None):
    """ET wall-clock times at which the scheduler fires in [start, until]."""
    clock = _FakeClock(start, until)
    fired = []
    trigger = Mock()
    trigger.is_set.return_value = False
    trigger.set.side_effect = lambda: fired.append(
        clock.current.astimezone(US_EASTERN).strftime('%m-%d %H:%M'))
    state = {'cycle_running': False, 'trigger_event': trigger,
             **(shared_state or {})}
    with patch('workers.datetime', Mock(wraps=datetime, now=clock.now)), \
            patch('workers.time.sleep', clock.sleep):
        try:
            workers.daily_scheduler(schedule_time, state)
        except _StopLoop:
            pass
    return fired


class TestDailyScheduler(unittest.TestCase):
    def test_fires_once_a_day_on_any_host_timezone(self):
        """SCHEDULE_TIME is documented as Eastern, but was compared with the
        host's local clock."""
        for zone in ("UTC", "America/New_York", "Asia/Tokyo"):
            with self.subTest(zone=zone), process_timezone(zone):
                self.assertEqual(
                    _scheduled_runs("20:00", _et(2026, 9, 1, 12, 0),
                                    _et(2026, 9, 3, 19, 0)),
                    ['09-01 20:00', '09-02 20:00'])

    def test_daylight_saving_changes_neither_shift_nor_repeat_a_run(self):
        """Naive arithmetic fired an hour early *and* again on time when the
        clocks went back, and an hour late when they went forward."""
        with process_timezone("America/New_York"):
            self.assertEqual(
                _scheduled_runs("20:00", _et(2026, 10, 31, 21, 0),
                                _et(2026, 11, 2, 12, 0)), ['11-01 20:00'])
            self.assertEqual(
                _scheduled_runs("20:00", _et(2026, 3, 7, 21, 0),
                                _et(2026, 3, 9, 12, 0)), ['03-08 20:00'])

    def test_skipped_while_a_cycle_is_running(self):
        self.assertEqual(
            _scheduled_runs("20:00", _et(2026, 9, 1, 12, 0),
                            _et(2026, 9, 2, 12, 0), {'cycle_running': True}),
            [])

    def test_does_not_clobber_a_pending_dashboard_request(self):
        """Dropping its job id would leave that job active forever."""
        event = threading.Event()
        event.set()
        flags = {'job_id': 'abc', 'dry_run': True}
        state = {'trigger_event': event, 'cycle_flags': flags}
        _scheduled_runs("20:00", _et(2026, 9, 1, 19, 0),
                        _et(2026, 9, 1, 21, 0), state)
        self.assertEqual(state['cycle_flags'], flags)

    def test_next_run_is_strictly_later(self):
        at_eight = _et(2026, 9, 1, 20, 0)
        self.assertEqual(workers.next_run_at("20:00", at_eight),
                         _et(2026, 9, 2, 20, 0))


class TestTriggeredCycles(unittest.IsolatedAsyncioTestCase):
    async def _run(self, run_full_cycle, flags):
        """Run exactly one triggered cycle; return (state, jobs)."""
        jobs = JobManager()
        if 'job_id' in flags:
            flags['job_id'] = jobs.start_job().job_id
        trigger = Mock()
        trigger.wait.side_effect = [False, True, _StopLoop()]
        state = {'trigger_event': trigger, 'cycle_flags': dict(flags),
                 'cycle_running': False, 'last_result': None}
        algorithm = Mock(run_full_cycle=run_full_cycle)
        with patch('workers.job_manager', jobs):
            with self.assertRaises(_StopLoop):
                await workers.run_triggered_cycles(algorithm, state)
        return state, jobs

    async def test_success_passes_flags_and_finishes_the_job(self):
        cycle = AsyncMock(return_value={'status': 'success', 'backtest_count': 4})
        state, jobs = await self._run(cycle, {'job_id': '', 'dry_run': True})
        self.assertTrue(cycle.call_args.kwargs['dry_run'])
        self.assertFalse(cycle.call_args.kwargs['force_backtest'])
        self.assertEqual(state['last_result']['status'], 'success')
        self.assertFalse(state['cycle_running'])
        self.assertEqual(state['cycle_flags'], {})
        job = jobs.list_jobs()[0]
        self.assertEqual(job['status'], 'done')
        self.assertEqual(job['result_summary'],
                         {'status': 'success', 'backtest_count': 4})

    async def test_crash_is_recorded_and_the_loop_survives(self):
        cycle = AsyncMock(side_effect=RuntimeError('boom'))
        state, jobs = await self._run(cycle, {'job_id': ''})
        self.assertEqual(state['last_result'],
                         {'status': 'error', 'error': 'boom'})
        self.assertFalse(state['cycle_running'])
        self.assertFalse(jobs.has_active())
        self.assertEqual(jobs.list_jobs()[0]['error'], 'boom')

    async def test_scheduled_cycle_has_no_job(self):
        cycle = AsyncMock(return_value={'status': 'market_closed'})
        state, jobs = await self._run(cycle, {})
        self.assertIsNone(cycle.call_args.kwargs['progress_cb'])
        self.assertEqual(jobs.list_jobs(), [])
        self.assertEqual(state['last_result']['status'], 'market_closed')


if __name__ == '__main__':
    unittest.main()
