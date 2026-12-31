"""Session metadata and per-strategy performance snapshots."""
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock, patch

import session_recorder

STRATEGIES = SimpleNamespace(
    STRATEGIES_ENABLED=['rsi_mean_reversion', 'leveraged_flow_portfolio'],
    STRATEGY_ALLOCATION={'rsi_mean_reversion': 0.85,
                         'leveraged_flow_portfolio': 0.15})
BUDGETS = {'rsi_mean_reversion': 85000.0, 'leveraged_flow_portfolio': 15000.0}


def _pos(qty, entry, current, strategy, closed=False, realized=None):
    return SimpleNamespace(
        quantity=qty, entry_price=entry, current_price=current,
        strategy_name=strategy, closed=closed, realized_return=realized)


class TestStrategyPerformance(unittest.TestCase):
    def setUp(self):
        self.storage = Mock()
        for target, value in (('session_recorder.globalConfig', STRATEGIES),
                              ('session_recorder.storage', self.storage)):
            patcher = patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_build_records(self):
        records = session_recorder.build_strategy_performance(100000.0, [
            _pos(100, 150.0, 155.0, 'rsi_mean_reversion'),
            _pos(50, 100.0, 95.0, 'rsi_mean_reversion'),
            _pos(-200, 10.0, 10.5, 'leveraged_flow_portfolio'),
            _pos(10, 20.0, 22.0, 'rsi_mean_reversion', closed=True,
                 realized=0.05),
        ], BUDGETS)

        by_name = {r['strategy_name']: r for r in records}
        self.assertEqual(set(by_name), set(BUDGETS))

        rsi = by_name['rsi_mean_reversion']
        self.assertEqual(rsi['open_positions'], 2)
        # 100*155 + 50*95
        self.assertAlmostEqual(rsi['open_market_value'], 20250.0)
        # (155-150)*100 + (95-100)*50 = 500 - 250
        self.assertAlmostEqual(rsi['unrealized_pnl'], 250.0)
        # 0.05 * 20 * 10
        self.assertAlmostEqual(rsi['realized_pnl'], 10.0)
        self.assertAlmostEqual(rsi['allocation_weight'], 0.85)
        self.assertEqual(rsi['budget_notional'], 85000.0)
        self.assertEqual(rsi['equity'], 100000.0)

        flow = by_name['leveraged_flow_portfolio']
        self.assertEqual(flow['open_positions'], 1)
        self.assertAlmostEqual(flow['open_market_value'], 2100.0)
        # short: (10.5-10.0) * (-200) = -100
        self.assertAlmostEqual(flow['unrealized_pnl'], -100.0)
        self.assertAlmostEqual(flow['realized_pnl'], 0.0)

    def test_position_with_missing_price_is_counted_but_not_valued(self):
        records = session_recorder.build_strategy_performance(
            1.0, [_pos(10, 20.0, None, 'rsi_mean_reversion')], {})
        self.assertEqual(records[0]['open_positions'], 1)
        self.assertEqual(records[0]['open_market_value'], 0.0)

    def test_saves_records_under_their_date(self):
        session_recorder.save_strategy_performance(
            {'equity': 100000.0}, [], lambda equity: BUDGETS)
        records, date = self.storage.save_strategy_performance.call_args[0]
        self.assertEqual(len(records), 2)
        self.assertEqual({r['snapshot_date'] for r in records}, {date})

    def test_snapshot_is_dated_by_the_eastern_trading_day(self):
        """20:30 ET on the 16th is already the 17th in UTC."""
        evening = datetime(2026, 11, 17, 1, 30, tzinfo=timezone.utc)
        with patch('utils.calendar.datetime') as clock:
            clock.now.return_value = evening
            records = session_recorder.build_strategy_performance(1.0, [], {})
        self.assertEqual(records[0]['snapshot_date'], '2026-11-16')

    def test_missing_account_data_does_not_overwrite_the_day(self):
        """get_account_info() returns {} on a broker error; that used to
        upsert equity 0 over the day's real snapshot."""
        session_recorder.save_strategy_performance({}, [], lambda equity: {})
        self.storage.save_strategy_performance.assert_not_called()

    def test_failure_is_non_fatal(self):
        self.storage.save_strategy_performance.side_effect = RuntimeError('boom')
        session_recorder.save_strategy_performance(
            {'equity': 1}, None, lambda equity: {})
        session_recorder.save_strategy_performance(
            {'equity': 1}, None, Mock(side_effect=RuntimeError('boom')))


class TestSaveSession(unittest.TestCase):
    def test_metadata_is_completed_and_saved(self):
        metadata = {'config': {}}
        with patch('session_recorder.storage') as storage:
            session_recorder.save_session(
                metadata, dry_run=True, backtest_count=3,
                account_info={'equity': 10.0, 'long_market_value': 4.0},
                trading_summary={'orders_placed': 2})
        saved = storage.save_metadata.call_args[0][0]
        self.assertEqual(saved, {
            'config': {}, 'backtest_count': 3, 'portfolio_value': 10.0,
            'long_market_value': 4.0, 'short_market_value': 0,
            'dry_run': True, 'trading_orders_placed': 2})


if __name__ == '__main__':
    unittest.main()
