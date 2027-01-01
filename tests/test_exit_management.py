"""Exits and stop refreshes run after the open and never strip protection."""
import os
import sys
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytz

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'app'))

from positions import Position, PositionsFetchError  # noqa: E402
from trading_engine import TradingEngine  # noqa: E402

ET = pytz.timezone('US/Eastern')


def at(hour, minute, day=28):
    return ET.localize(datetime(2026, 12, day, hour, minute))


class TestExitManagement(unittest.TestCase):

    def setUp(self):
        with patch('trading_engine.data_provider'):
            self.engine = TradingEngine()
        self.engine.enforce_rth_entries = True
        self.engine.trading_client = Mock()
        self.pm = Mock()
        self.pm.positions = []
        self.engine._positions_manager = self.pm
        for name, value in (
                ('calculate_todays_stop_loss_and_take_profit', (95.0, 115.0)),
                ('_get_current_price', 100.0),
                ('_release_shares_for_exit', True)):
            p = patch.object(self.engine, name, return_value=value)
            p.start()
            self.addCleanup(p.stop)

    def _hold(self, *symbols, days=2, strategy='rsi_mean_reversion'):
        held = [Position(
            symbol=s, quantity=10.0, entry_price=100.0, current_price=100.0,
            current_rsi=50.0, alpha=0.1,
            entry_date=datetime.now(timezone.utc) - timedelta(days=days),
            stop_loss_price=95.0, take_profit_price=115.0,
            rsi_period=5, rsi_lower=30, rsi_upper=70,
            strategy_name=strategy) for s in symbols]
        self.pm.positions = held
        self.pm.get_and_reconcile_positions.return_value = held
        return held

    def _closed_market(self, closed=True):
        return patch('trading_engine.is_regular_trading_hours',
                     return_value=not closed)

    # -- overnight cycle ----------------------------------------------------

    def test_overnight_cycle_leaves_orders_alone(self):
        self._hold('BDX', days=90)
        with self._closed_market(), \
                patch.object(self.engine, 'update_portfolio_orders') as update, \
                patch.object(self.engine, '_refresh_order_statuses'):
            self.engine.execute_trading_session([])
        update.assert_not_called()

    def test_cycle_during_market_hours_still_updates(self):
        self._hold('BDX')
        with self._closed_market(False), \
                patch.object(self.engine, 'flush_queued_entries'), \
                patch.object(self.engine, 'update_portfolio_orders') as update, \
                patch.object(self.engine, '_refresh_order_statuses'):
            self.engine.execute_trading_session([])
        update.assert_called_once()

    def test_opposite_signal_overnight_is_deferred_then_run_once(self):
        self._hold('NU')
        with patch.object(self.engine, 'close_position_at_market',
                          return_value=True) as close, \
                patch.object(self.engine, 'place_oco_close_order') as oco:
            with self._closed_market():
                self.assertFalse(
                    self.engine._exit_opposite_position('NU', 'short'))
            close.assert_not_called()
            self.engine._release_shares_for_exit.assert_not_called()

            out = self.engine.manage_open_positions(as_of=at(9, 40))
            self.assertTrue(out['done'])
            self.assertEqual(close.call_args[0][1], 'opposite_signal')
            oco.assert_not_called()
            self.assertEqual(self.engine._deferred_opposite_exits, {})

    # -- after the open -----------------------------------------------------

    def test_waits_for_open_and_start_delay(self):
        self._hold('AAA')
        self.assertTrue(
            self.engine.manage_open_positions(as_of=at(1, 30))['done'])
        self.assertFalse(
            self.engine.manage_open_positions(as_of=at(9, 31))['done'])
        self.pm.get_and_reconcile_positions.assert_not_called()

    def test_max_hold_exit_and_stop_refresh(self):
        old, new = self._hold('BDX')[0], self._hold('AAA')[0]
        old.entry_date = datetime.now(timezone.utc) - timedelta(days=90)
        self.pm.get_and_reconcile_positions.return_value = [old, new]
        with patch.object(self.engine, 'close_position_at_market',
                          return_value=True) as close, \
                patch.object(self.engine, 'place_oco_close_order',
                             return_value=True) as oco:
            out = self.engine.manage_open_positions(as_of=at(9, 40))
        close.assert_called_once_with(old, 'max_hold_days')
        self.assertEqual([c[0][0] for c in oco.call_args_list], ['AAA'])
        self.assertTrue(out['done'])

    def test_failed_exit_gets_stop_back_and_is_retried(self):
        self._hold('BDX', days=90)
        with patch.object(self.engine, 'close_position_at_market',
                          side_effect=[False, True]) as close, \
                patch.object(self.engine, 'place_oco_close_order',
                             return_value=True) as oco:
            first = self.engine.manage_open_positions(as_of=at(9, 40))
            oco.assert_called_once()
            self.assertFalse(first['done'])
            second = self.engine.manage_open_positions(as_of=at(9, 41))
        self.assertTrue(second['done'])
        self.assertEqual(close.call_count, 2)

    def test_only_failed_symbols_are_retried_then_slow_down(self):
        self._hold('AAA', 'BBB')
        with patch.object(self.engine, 'place_oco_close_order',
                          side_effect=lambda s, *a, **k: s == 'AAA') as oco:
            for when in (at(9, 40), at(9, 41), at(10, 45), at(10, 46),
                         at(11, 16)):
                self.assertFalse(
                    self.engine.manage_open_positions(as_of=when)['done'])
        self.assertEqual([c[0][0] for c in oco.call_args_list],
                         ['AAA', 'BBB', 'BBB', 'BBB', 'BBB'])

    def test_new_day_starts_over(self):
        self._hold('AAA')
        with patch.object(self.engine, 'place_oco_close_order',
                          return_value=True) as oco:
            self.engine.manage_open_positions(as_of=at(9, 40))
            self.engine.manage_open_positions(as_of=at(9, 41))
            self.engine.manage_open_positions(as_of=at(9, 40, day=29))
        self.assertEqual(oco.call_count, 2)

    def test_broker_outage_is_retried(self):
        self.pm.get_and_reconcile_positions.side_effect = PositionsFetchError('x')
        out = self.engine.manage_open_positions(as_of=at(9, 40))
        self.assertFalse(out['done'])

    def test_portfolio_positions_are_untouched(self):
        self._hold('KIM', days=90, strategy='momentum_rank')
        with patch.object(self.engine, 'close_position_at_market') as close, \
                patch.object(self.engine, 'place_oco_close_order') as oco:
            self.assertTrue(
                self.engine.manage_open_positions(as_of=at(9, 40))['done'])
        close.assert_not_called()
        oco.assert_not_called()

    def _slow_exit(self, order_status):
        """Max-hold exit accepted but unfilled; then its order has a status."""
        self._hold('BDX', days=90)
        for name, value in (('place_market_close_order', 'o1'),
                            ('_wait_for_order_fill_status', (None, 'new')),
                            ('place_oco_close_order', True)):
            p = patch.object(self.engine, name, return_value=value)
            p.start()
            self.addCleanup(p.stop)
        first = self.engine.manage_open_positions(as_of=at(9, 40))
        self.assertFalse(first['done'])
        self.engine.trading_client.get_order_by_id.return_value = (
            SimpleNamespace(status=order_status))
        return self.engine.manage_open_positions(as_of=at(10, 45))

    def test_slow_exit_that_fills_is_done(self):
        self.assertTrue(self._slow_exit('filled')['done'])
        self.assertFalse(self.engine.has_unconfirmed_exits())
        self.engine.place_market_close_order.assert_called_once()

    def test_slow_exit_still_working_is_not_resubmitted(self):
        self.assertFalse(self._slow_exit('new')['done'])
        self.assertTrue(self.engine.has_unconfirmed_exits())
        self.engine.place_market_close_order.assert_called_once()
        self.engine.place_oco_close_order.assert_not_called()

    def test_slow_exit_that_dies_is_retried_at_once(self):
        self._slow_exit('canceled')
        self.pm.reopen_failed_close.assert_called_once_with('BDX')
        self.assertEqual(self.engine.place_market_close_order.call_count, 2)

    # -- market-hours building blocks ---------------------------------------

    def test_failed_opposite_exit_restores_stop(self):
        self._hold('NU')
        with self._closed_market(False), \
                patch.object(self.engine, 'close_position_at_market',
                             return_value=False), \
                patch.object(self.engine, 'place_oco_close_order',
                             return_value=True) as oco:
            self.assertFalse(self.engine._exit_opposite_position('NU', 'short'))
        oco.assert_called_once_with('NU', 10.0, 95.0, 115.0, side='long')

    def test_held_stop_leg_is_replaced_during_market_hours(self):
        """An OCO's stop leg is normally `held`; that must not block a refresh."""
        self.engine.trading_client.get_orders.return_value = [
            SimpleNamespace(id='tp', symbol='AAA', status='new'),
            SimpleNamespace(id='sl', symbol='AAA', status='held')]
        self.engine.trading_client.get_open_position.return_value = (
            SimpleNamespace(qty_available='0'))
        with self._closed_market(False), \
                patch.object(self.engine, '_wait_for_orders_cancelled',
                             return_value=True), \
                patch.object(self.engine, '_wait_for_position_qty_available'), \
                patch.object(self.engine, '_make_unique_client_order_id',
                             return_value='cid'), \
                patch('trading_engine.storage'):
            self.assertTrue(
                self.engine.place_oco_close_order('AAA', 10, 95.0, 115.0))
        self.engine.trading_client.submit_order.assert_called_once()


if __name__ == '__main__':
    unittest.main()
