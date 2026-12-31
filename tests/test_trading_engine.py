#!/usr/bin/env python3
"""Unit tests for the trading_engine module."""
import os
import sys
import unittest
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd
from alpaca.trading.enums import OrderSide

# Add the app directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'app'))

from positions import Position  # noqa: E402
from trading_engine import (  # noqa: E402
    TradingEngine, TradingOpportunity, _is_insufficient_qty_error,
)


class TestTradingOpportunity(unittest.TestCase):
    """Test cases for the TradingOpportunity dataclass."""

    def test_trading_opportunity_creation(self):
        opportunity = TradingOpportunity(
            symbol="AAPL",
            current_rsi=25.0,
            target_rsi_lower=30,
            target_rsi_upper=70,
            rsi_period=14,
            backtest_return=0.15,
            alpha=0.05,
            win_rate=0.65,
            entry_price=150.00,
            stop_loss_price=140.00,
            take_profit_price=160.00,
            num_trades=10,
        )

        self.assertEqual(opportunity.symbol, "AAPL")
        self.assertEqual(opportunity.rsi_period, 14)
        self.assertEqual(opportunity.num_trades, 10)


class TestTradingEngine(unittest.TestCase):
    """Test cases for current TradingEngine behavior."""

    def setUp(self):
        with patch('trading_engine.data_provider'):
            self.engine = TradingEngine()
        self.engine._positions_manager = Mock()
        self.engine._positions_manager.positions = []
        self.engine._positions_manager.open_position = Mock()
        self.engine._positions_manager.close_position = Mock()
        # Unit tests must not block on the best-effort entry fill wait, nor
        # reach the real broker to resolve asset shortability.
        self.engine.ENTRY_FILL_WAIT_SECONDS = 0
        self.engine._is_shortable = Mock(return_value=True)
        # Order-mechanics tests mock the broker and are time-independent; the
        # RTH entry guard has dedicated coverage in test_rth_guard.py.
        self.engine.enforce_rth_entries = False

    def test_positions_manager_starts_none(self):
        """Before injection, _positions_manager is None."""
        with patch('trading_engine.data_provider'):
            engine = TradingEngine()
        self.assertIsNone(engine._positions_manager)

    def test_set_positions_manager_injects_shared_instance(self):
        """set_positions_manager injects a shared PositionsManager instance."""
        with patch('trading_engine.data_provider'):
            engine = TradingEngine()
        mock_manager = Mock()
        engine.set_positions_manager(mock_manager)
        self.assertIs(engine._positions_manager, mock_manager)

    @patch('trading_engine.logger')
    def test_set_dry_run_mode_logs_only_on_change(self, mock_logger):
        """Repeated bar-loop mode synchronization must not spam the logs."""
        self.engine.set_dry_run_mode(False)
        mock_logger.info.assert_not_called()

        self.engine.set_dry_run_mode(True)
        self.engine.set_dry_run_mode(True)
        mock_logger.info.assert_called_once_with(
            "🌵 DRY RUN MODE ENABLED - No actual orders will be placed")
        self.assertTrue(self.engine.dry_run)

        self.engine.set_dry_run_mode(False)
        self.engine.set_dry_run_mode(False)
        self.assertEqual(mock_logger.info.call_count, 2)
        mock_logger.info.assert_called_with(
            "🚀 LIVE TRADING MODE ENABLED - Orders will be placed")
        self.assertFalse(self.engine.dry_run)

    def test_session_fails_closed_when_broker_positions_unavailable(self):
        """A failed broker positions fetch must skip entries, touch no
        exits/orders, and persist nothing."""
        from positions import PositionsFetchError
        self.engine.dry_run = False
        pm = self.engine._positions_manager
        pm.get_and_reconcile_positions.side_effect = PositionsFetchError("503")
        pm.persist_positions = Mock()
        self.engine.update_portfolio_orders = Mock()
        self.engine.identify_purchases = Mock()
        self.engine.identify_and_execute_shorts = Mock()
        with patch('trading_engine.storage') as mock_storage:
            mock_storage.get_open_orders_stored.return_value = []
            summary = self.engine.execute_trading_session([Mock()])
        self.engine.identify_purchases.assert_not_called()
        self.engine.identify_and_execute_shorts.assert_not_called()
        self.engine.update_portfolio_orders.assert_not_called()
        pm.persist_positions.assert_not_called()
        self.assertTrue(any("unavailable" in e for e in summary['errors']))

    def test_place_order_refused_while_reconcile_failed(self):
        """Bar-loop/queued entries share _place_order: refuse when the last
        reconcile failed."""
        self.engine.set_dry_run_mode(False)
        self.engine.trading_client = Mock()
        self.engine._positions_manager.reconcile_ok = False
        opp = TradingOpportunity(
            symbol="AAPL", current_rsi=25.0, target_rsi_lower=30,
            target_rsi_upper=70, rsi_period=14, backtest_return=0.15,
            alpha=0.05, win_rate=0.9, entry_price=100.0,
            stop_loss_price=95.0, take_profit_price=110.0, num_trades=10)
        self.assertFalse(self.engine.place_buy_order(opp, 5))
        self.engine.trading_client.submit_order.assert_not_called()

    def test_execute_trading_session_persists_without_backtest_results(self):
        """Positions reconciled from the broker must still persist even when
        there are no new backtest results (regression: the early return used
        to skip persist_positions entirely)."""
        self.engine.dry_run = False
        self.engine._positions_manager.get_and_reconcile_positions.return_value = []
        self.engine._positions_manager.persist_positions = Mock()
        # Guard: no entry/short execution should happen without results.
        self.engine.identify_purchases = Mock()
        self.engine.identify_and_execute_shorts = Mock()
        with patch('trading_engine.storage') as mock_storage:
            mock_storage.get_open_orders_stored.return_value = []
            summary = self.engine.execute_trading_session([])

        self.engine._positions_manager.persist_positions.assert_called_once()
        self.engine.identify_purchases.assert_not_called()
        self.engine.identify_and_execute_shorts.assert_not_called()
        self.assertEqual(summary['opportunities_found'], 0)
        self.assertFalse(summary['dry_run'])

    def _result(self, symbol, alpha=0.1, win_rate=0.9, num_trades=10):
        r = Mock()
        r.symbol = symbol
        r.params = {"rsi_period": 14, "rsi_lower": 30, "rsi_upper": 70}
        r.total_return = 0.2
        r.alpha = alpha
        r.win_rate = win_rate
        r.num_trades = num_trades
        r.composite_score = 5.0
        r.direction = "long"
        return r

    def _position(self, symbol="AAPL", days_ago=1):
        return Position(
            symbol=symbol,
            quantity=10.0,
            entry_price=100.0,
            current_price=101.0,
            current_rsi=40.0,
            entry_date=datetime.now() - timedelta(days=days_ago),
            alpha=0.1,
            rsi_period=14, rsi_lower=30, rsi_upper=70,
            stop_loss_price=95.0,
            take_profit_price=110.0,
            closed=False,
        )

    def test_identify_buying_opportunities_filters_and_cross(self):
        good = self._result("AAPL", alpha=0.2, win_rate=0.95, num_trades=12)
        bad = self._result("TSLA", alpha=-0.1, win_rate=0.95, num_trades=12)

        def rsi_side_effect(symbol, _period):
            if symbol == "AAPL":
                return (25.0, 35.0)  # Crossed below
            return (20.0, 25.0)  # No cross

        with patch.object(self.engine, '_get_rsi_with_previous', side_effect=rsi_side_effect), \
                patch.object(self.engine, '_get_current_price', return_value=150.0), \
                patch.object(self.engine, '_compute_rsi_take_profit', return_value=170.0):
            opportunities = self.engine.identify_buying_opportunities([
                                                                      good, bad])

        self.assertEqual(len(opportunities), 1)
        self.assertEqual(opportunities[0].symbol, "AAPL")
        self.assertEqual(opportunities[0].take_profit_price, 170.0)

    @patch('trading_engine.data_provider')
    def test_calculate_position_sizes(self, mock_data_provider):
        mock_data_provider.get_account_info.return_value = {
            'cash': 50000.0,
            'equity': 100000.0,
            'buying_power': 200000.0,
        }
        opp = TradingOpportunity(
            symbol="AAPL",
            current_rsi=25.0,
            target_rsi_lower=30,
            target_rsi_upper=70,
            rsi_period=14,
            backtest_return=0.15,
            alpha=0.05,
            win_rate=0.9,
            entry_price=100.0,
            stop_loss_price=95.0,
            take_profit_price=110.0,
            num_trades=10,
        )

        allocations = self.engine.calculate_position_sizes([opp])

        self.assertEqual(len(allocations), 1)
        self.assertEqual(allocations[0][0].symbol, "AAPL")
        self.assertGreater(allocations[0][1], 0)

    def test_place_buy_order_dry_run_returns_true(self):
        self.engine.set_dry_run_mode(True)
        opp = TradingOpportunity(
            symbol="AAPL",
            current_rsi=25.0,
            target_rsi_lower=30,
            target_rsi_upper=70,
            rsi_period=14,
            backtest_return=0.15,
            alpha=0.05,
            win_rate=0.9,
            entry_price=100.0,
            stop_loss_price=95.0,
            take_profit_price=110.0,
            num_trades=10,
        )

        result = self.engine.place_buy_order(opp, 5)

        # Dry-run simulates success (consistent with OCO/market-close).
        self.assertTrue(result)
        # No position is opened and no order is persisted in dry-run.
        self.engine._positions_manager.open_position.assert_not_called()

    def test_place_buy_order_live_success_adds_position(self):
        self.engine.set_dry_run_mode(False)
        self.engine.trading_client = Mock()
        self.engine.trading_client.submit_order.return_value = Mock(
            id="order_1")
        opp = TradingOpportunity(
            symbol="AAPL",
            current_rsi=25.0,
            target_rsi_lower=30,
            target_rsi_upper=70,
            rsi_period=14,
            backtest_return=0.15,
            alpha=0.05,
            win_rate=0.9,
            entry_price=100.0,
            stop_loss_price=95.0,
            take_profit_price=110.0,
            num_trades=10,
        )

        with patch.object(self.engine, '_make_unique_client_order_id',
                          return_value="AAPL-BUY-TEST"), \
                patch.object(self.engine, '_wait_for_entry_fill',
                             return_value=(100.0, 5.0, 'filled')), \
                patch.object(self.engine, 'place_oco_close_order',
                             return_value=True), \
                patch('trading_engine.storage.save_orders') as mock_save_orders:
            result = self.engine.place_buy_order(opp, 5)

        self.assertTrue(result)
        self.engine._positions_manager.open_position.assert_called_once()
        mock_save_orders.assert_called_once()
        created = self.engine._positions_manager.open_position.call_args[0][0]
        self.assertEqual(created.client_order_id, "AAPL-BUY-TEST")
        self.assertEqual(created.order_id, "order_1")
        saved = mock_save_orders.call_args[0][0][0]
        self.assertEqual(saved.leg, "entry")

    def test_place_buy_order_arms_oco_after_confirmed_fill(self):
        """Brackets are deferred: a simple entry is submitted, then the OCO is
        armed only once the fill is confirmed (D2)."""
        self.engine.set_dry_run_mode(False)
        self.engine.trading_client = Mock()
        self.engine.trading_client.submit_order.return_value = SimpleNamespace(
            id="order_1")
        opp = TradingOpportunity(
            symbol="AAPL",
            current_rsi=25.0,
            target_rsi_lower=30,
            target_rsi_upper=70,
            rsi_period=14,
            backtest_return=0.15,
            alpha=0.05,
            win_rate=0.9,
            entry_price=100.0,
            stop_loss_price=95.0,
            take_profit_price=110.0,
            num_trades=10,
        )

        with patch.object(self.engine, '_make_unique_client_order_id',
                          return_value="AAPL-BUY-TEST"), \
                patch.object(self.engine, '_wait_for_entry_fill',
                             return_value=(100.0, 5.0, 'filled')), \
                patch.object(self.engine, 'place_oco_close_order',
                             return_value=True) as mock_oco, \
                patch('trading_engine.storage.save_orders'):
            result = self.engine.place_buy_order(opp, 5)

        self.assertTrue(result)
        # The entry must be a simple order (no bracket children on submit).
        submitted = self.engine.trading_client.submit_order.call_args[0][0]
        self.assertIsNone(getattr(submitted, 'stop_loss', None))
        self.assertIsNone(getattr(submitted, 'take_profit', None))
        # Protection is armed after the fill, against the filled quantity.
        mock_oco.assert_called_once_with(
            "AAPL", 5.0, 95.0, 110.0, side="long")

    def test_place_buy_order_cancels_unfilled_entry(self):
        """An entry that does not confirm is cancelled; no brackets are armed."""
        self.engine.set_dry_run_mode(False)
        self.engine.trading_client = Mock()
        self.engine.trading_client.submit_order.return_value = SimpleNamespace(
            id="order_1")
        opp = TradingOpportunity(
            symbol="AAPL", current_rsi=25.0, target_rsi_lower=30,
            target_rsi_upper=70, rsi_period=14, backtest_return=0.15,
            alpha=0.05, win_rate=0.9, entry_price=100.0,
            stop_loss_price=95.0, take_profit_price=110.0, num_trades=10,
        )

        with patch.object(self.engine, '_make_unique_client_order_id',
                          return_value="AAPL-BUY-TEST"), \
                patch.object(self.engine, '_wait_for_entry_fill',
                             return_value=(None, None, 'new')), \
                patch.object(self.engine, '_cancel_entry_order') as mock_cancel, \
                patch.object(self.engine, 'place_oco_close_order') as mock_oco, \
                patch('trading_engine.storage.save_orders'):
            self.engine.trading_client.get_order_by_id.return_value = \
                SimpleNamespace(status='canceled', filled_qty='0',
                                filled_avg_price=None)
            result = self.engine.place_buy_order(opp, 5)

        # Unconfirmed + nothing filled after the cancel: no phantom position.
        self.assertFalse(result)
        mock_cancel.assert_called_once_with("order_1")
        mock_oco.assert_not_called()
        self.engine._positions_manager.open_position.assert_not_called()

    def test_place_buy_order_fill_races_cancel_records_actual_fill(self):
        """Entry that filled (partially) before the cancel settled is recorded
        with the actual filled qty/price and protected for that qty."""
        self.engine.set_dry_run_mode(False)
        self.engine.trading_client = Mock()
        self.engine.trading_client.submit_order.return_value = SimpleNamespace(
            id="order_1")
        self.engine.trading_client.get_order_by_id.return_value = SimpleNamespace(
            status='canceled', filled_qty='3', filled_avg_price='100.25')
        opp = TradingOpportunity(
            symbol="AAPL", current_rsi=25.0, target_rsi_lower=30,
            target_rsi_upper=70, rsi_period=14, backtest_return=0.15,
            alpha=0.05, win_rate=0.9, entry_price=100.0,
            stop_loss_price=95.0, take_profit_price=110.0, num_trades=10,
        )
        with patch.object(self.engine, '_make_unique_client_order_id',
                          return_value="AAPL-BUY-TEST"), \
                patch.object(self.engine, '_wait_for_entry_fill',
                             return_value=(None, None, 'partially_filled')), \
                patch.object(self.engine, '_cancel_entry_order'), \
                patch.object(self.engine, 'place_oco_close_order',
                             return_value=True) as mock_oco, \
                patch('trading_engine.storage.save_orders') as mock_save:
            result = self.engine.place_buy_order(opp, 5)

        self.assertTrue(result)
        created = self.engine._positions_manager.open_position.call_args[0][0]
        self.assertEqual(created.quantity, 3.0)
        self.assertEqual(created.entry_price, 100.25)
        mock_oco.assert_called_once_with("AAPL", 3.0, 95.0, 110.0, side="long")
        self.assertEqual(mock_save.call_args[0][0][0].qty, 3.0)

    def test_place_buy_order_records_actual_filled_qty_on_partial_fill(self):
        """A confirmed fill with filled_qty < requested records filled_qty."""
        self.engine.set_dry_run_mode(False)
        self.engine.trading_client = Mock()
        self.engine.trading_client.submit_order.return_value = SimpleNamespace(
            id="order_1")
        opp = TradingOpportunity(
            symbol="AAPL", current_rsi=25.0, target_rsi_lower=30,
            target_rsi_upper=70, rsi_period=14, backtest_return=0.15,
            alpha=0.05, win_rate=0.9, entry_price=100.0,
            stop_loss_price=95.0, take_profit_price=110.0, num_trades=10,
        )
        with patch.object(self.engine, '_make_unique_client_order_id',
                          return_value="AAPL-BUY-TEST"), \
                patch.object(self.engine, '_wait_for_entry_fill',
                             return_value=(100.0, 4.0, 'filled')), \
                patch.object(self.engine, 'place_oco_close_order',
                             return_value=True), \
                patch('trading_engine.storage.save_orders'):
            self.assertTrue(self.engine.place_buy_order(opp, 5))
        created = self.engine._positions_manager.open_position.call_args[0][0]
        self.assertEqual(created.quantity, 4.0)

    def test_place_buy_order_rejected_records_no_position(self):
        """A terminally rejected entry must not create a phantom position."""
        self.engine.set_dry_run_mode(False)
        self.engine.trading_client = Mock()
        self.engine.trading_client.submit_order.return_value = SimpleNamespace(
            id="order_1")
        opp = TradingOpportunity(
            symbol="AAPL", current_rsi=25.0, target_rsi_lower=30,
            target_rsi_upper=70, rsi_period=14, backtest_return=0.15,
            alpha=0.05, win_rate=0.9, entry_price=100.0,
            stop_loss_price=95.0, take_profit_price=110.0, num_trades=10,
        )

        with patch.object(self.engine, '_make_unique_client_order_id',
                          return_value="AAPL-BUY-TEST"), \
                patch.object(self.engine, '_wait_for_entry_fill',
                             return_value=(None, None, 'rejected')), \
                patch.object(self.engine, 'place_oco_close_order') as mock_oco, \
                patch('trading_engine.storage.save_orders'):
            result = self.engine.place_buy_order(opp, 5)

        self.assertFalse(result)
        self.engine._positions_manager.open_position.assert_not_called()
        mock_oco.assert_not_called()

    def test_wait_for_entry_fill_reports_filled_qty(self):
        """The fill poller returns price, filled qty, and status."""
        self.engine.set_dry_run_mode(False)
        self.engine.trading_client = Mock()
        self.engine.trading_client.get_order_by_id.return_value = SimpleNamespace(
            status="filled", filled_avg_price="100.50", filled_qty="4")
        price, qty, status = self.engine._wait_for_entry_fill(
            "order_1", timeout=1.0)
        self.assertEqual(price, 100.50)
        self.assertEqual(qty, 4.0)
        self.assertEqual(status, "filled")

    def test_place_market_close_order_retries_on_short_sell_block(self):
        """A close rejected because an entry BUY is live is retried once."""
        self.engine.set_dry_run_mode(False)
        self.engine.trading_client = Mock()
        self.engine.trading_client.submit_order.side_effect = [
            Exception("cannot open a short sell while a long buy order is open"),
            SimpleNamespace(id="exit_1"),
        ]

        with patch.object(self.engine, '_cancel_open_orders_for_symbol',
                          return_value=["blocker"]), \
                patch.object(self.engine, '_wait_for_orders_cancelled',
                             return_value=True), \
                patch('trading_engine.storage.save_orders'):
            order_id = self.engine.place_market_close_order(
                "AAPL", 5, "test", side="long")

        self.assertEqual(order_id, "exit_1")
        self.assertEqual(self.engine.trading_client.submit_order.call_count, 2)

    def test_place_oco_close_order_dry_run(self):
        self.engine.set_dry_run_mode(True)

        result = self.engine.place_oco_close_order(
            "AAPL", 10, 95.0, 110.0, side="long")

        self.assertTrue(result)

    def test_oco_stop_leg_is_plain_stop(self):
        """Protective stop must be a plain stop (no limit) so gaps still fill."""
        self.engine.set_dry_run_mode(False)
        self.engine.trading_client = Mock()
        with patch.object(self.engine, '_get_current_price',
                          return_value=100.0), \
                patch.object(self.engine, '_cancel_open_orders_for_symbol',
                             return_value=[]), \
                patch.object(self.engine, '_wait_for_position_qty_available',
                             return_value=True), \
                patch.object(self.engine, '_make_unique_client_order_id',
                             return_value="cid"), \
                patch.object(self.engine, '_submit_oco_with_retry',
                             return_value=SimpleNamespace(id="oco1")) as sub, \
                patch('trading_engine.storage'):
            self.engine.place_oco_close_order(
                "AAPL", 10, 95.0, 110.0, side="long")
        req = sub.call_args[0][0]
        self.assertEqual(req.stop_loss.stop_price, 95.0)
        self.assertIsNone(req.stop_loss.limit_price)

    def test_ohlcv_cache_refetches_when_lookback_not_covered(self):
        """A 14-day cached fetch must not satisfy a later 60-day request."""
        df = pd.DataFrame({'close': [1.0, 2.0, 3.0, 4.0]})
        with patch('trading_engine.data_provider') as dp:
            dp.get_single_stock_bars.return_value = df
            self.engine._fetch_ohlcv_once("AAPL", 7)
            self.engine._fetch_ohlcv_once("AAPL", 7)
            self.assertEqual(dp.get_single_stock_bars.call_count, 1)
            self.engine._fetch_ohlcv_once("AAPL", 60)
            self.assertEqual(dp.get_single_stock_bars.call_count, 2)
            # Now the long fetch covers the short request too.
            self.engine._fetch_ohlcv_once("AAPL", 7)
            self.assertEqual(dp.get_single_stock_bars.call_count, 2)

    def test_ohlcv_cache_expires_after_ttl(self):
        df = pd.DataFrame({'close': [1.0, 2.0, 3.0, 4.0]})
        with patch('trading_engine.data_provider') as dp:
            dp.get_single_stock_bars.return_value = df
            self.engine._fetch_ohlcv_once("AAPL", 7)
            start, fetched_at = self.engine._ohlcv_meta["AAPL"]
            self.engine._ohlcv_meta["AAPL"] = (
                start, fetched_at - self.engine.OHLCV_CACHE_TTL_SECONDS - 1)
            self.engine._fetch_ohlcv_once("AAPL", 7)
            self.assertEqual(dp.get_single_stock_bars.call_count, 2)

    def test_new_positions_remaining_counts_today_open_and_closed(self):
        from utils import utc_now
        today_open = self._position("A", days_ago=0)
        today_open.entry_date = utc_now()
        today_closed = self._position("B", days_ago=0)
        today_closed.entry_date = utc_now()
        today_closed.closed = True
        old = self._position("C", days_ago=5)
        self.engine._positions_manager.positions = [
            today_open, today_closed, old]
        with patch('trading_engine.globalConfig') as cfg:
            cfg.MAX_NEW_POSITIONS_PER_DAY = 3
            self.assertEqual(self.engine._new_positions_remaining_today(), 1)
            cfg.MAX_NEW_POSITIONS_PER_DAY = 2
            self.assertEqual(self.engine._new_positions_remaining_today(), 0)

    @patch('trading_engine.data_provider')
    def test_position_sizes_respect_daily_cap_already_used(self, mock_dp):
        from utils import utc_now
        mock_dp.get_account_info.return_value = {
            'cash': 50000.0, 'equity': 100000.0, 'buying_power': 100000.0}
        opened = self._position("MSFT", days_ago=0)
        opened.entry_date = utc_now()
        self.engine._positions_manager.positions = [opened]
        opp = TradingOpportunity(
            symbol="AAPL", current_rsi=25.0, target_rsi_lower=30,
            target_rsi_upper=70, rsi_period=14, backtest_return=0.15,
            alpha=0.05, win_rate=0.9, entry_price=100.0,
            stop_loss_price=95.0, take_profit_price=110.0, num_trades=10)
        with patch('trading_engine.globalConfig') as cfg:
            cfg.POSITION_SIZE_PCT = 0.1
            cfg.MAX_SHORT_LONG_RATIO = 0.30
            cfg.MAX_NEW_POSITIONS_PER_DAY = 1
            cfg.MAX_POSITIONS = 10
            cfg.MIN_CASH_PCT = 0.1
            self.assertEqual(self.engine.calculate_position_sizes([opp]), [])

    @patch('trading_engine.data_provider')
    def test_short_sizing_requires_buying_power(self, mock_dp):
        mock_dp.get_account_info.return_value = {
            'cash': 0.0, 'equity': 100000.0, 'buying_power': 0.0}
        self.engine._positions_manager.positions = []
        opp = TradingOpportunity(
            symbol="AAPL", current_rsi=75.0, target_rsi_lower=30,
            target_rsi_upper=70, rsi_period=14, backtest_return=0.15,
            alpha=0.05, win_rate=0.9, entry_price=200.0,
            stop_loss_price=210.0, take_profit_price=170.0, num_trades=10,
            direction="short")
        with patch('trading_engine.globalConfig') as cfg:
            cfg.POSITION_SIZE_PCT = 0.1
            cfg.MAX_SHORT_LONG_RATIO = 0.30
            cfg.MAX_NEW_POSITIONS_PER_DAY = 2
            cfg.MAX_POSITIONS = 10
            cfg.MIN_CASH_PCT = 0.1
            self.assertEqual(
                self.engine.calculate_short_position_sizes([opp]), [])
            # Buying power only just above the buffer caps notional to it.
            mock_dp.get_account_info.return_value = {
                'cash': 50000.0, 'equity': 100000.0, 'buying_power': 10400.0}
            allocs = self.engine.calculate_short_position_sizes([opp])
        # cap = 10400 - 10000 = 400 -> 2 shares @ 200
        self.assertEqual(allocs[0][1], 2)

    def test_place_market_sell_order_dry_run(self):
        self.engine.set_dry_run_mode(True)

        result = self.engine.place_market_sell_order(
            "AAPL", 10, "max_hold_days")

        self.assertTrue(result)

    def test_update_portfolio_orders_enforces_max_hold_days(self):
        expired = self._position("AAPL", days_ago=90)
        active = self._position("MSFT", days_ago=2)
        summary = {
            'orders_placed': 0,
            'positions_exited': 0,
            'opportunities_found': 0,
            'new_positions': 0,
            'errors': [],
            'dry_run': False,
        }

        with patch.object(self.engine, 'close_position_at_market', return_value=True) as mock_close, \
                patch.object(self.engine, 'calculate_todays_stop_loss_and_take_profit', return_value=(90.0, 115.0)), \
                patch.object(self.engine, 'place_oco_close_order', return_value=True):
            out = self.engine.update_portfolio_orders(
                summary, [expired, active])

        self.assertEqual(out['positions_exited'], 1)
        self.assertEqual(out['orders_placed'], 1)
        mock_close.assert_called_once_with(expired, "max_hold_days")

    def test_identify_shorting_opportunities_cross_above(self):
        """Short opportunity fires on RSI cross-above rsi_upper."""
        long_r = self._result("AAPL", alpha=0.1, win_rate=0.9, num_trades=10)
        long_r.direction = "long"
        short_r = self._result("AAPL", alpha=0.15, win_rate=0.9, num_trades=10)
        short_r.direction = "short"

        # RSI cross-above: current=75, previous=65 (crossed above 70)
        def rsi_side_effect(symbol, _period):
            return (75.0, 65.0)

        with patch.object(self.engine, '_get_rsi_with_previous', side_effect=rsi_side_effect), \
                patch.object(self.engine, '_get_current_price', return_value=200.0), \
                patch.object(self.engine, '_compute_rsi_cover_price', return_value=170.0):
            opportunities = self.engine.identify_shorting_opportunities([
                                                                        long_r, short_r])

        self.assertEqual(len(opportunities), 1)
        self.assertEqual(opportunities[0].symbol, "AAPL")
        self.assertEqual(opportunities[0].direction, "short")
        # Stop loss for short should be above entry: 200 * 1.05 = 210
        self.assertAlmostEqual(
            opportunities[0].stop_loss_price, 210.0, places=1)
        self.assertEqual(opportunities[0].take_profit_price, 170.0)

    def test_short_opportunity_excludes_if_no_cross(self):
        """Short opportunity should not fire if RSI hasn't crossed above rsi_upper yet."""
        results = [self._result("AAPL")]
        results[0].direction = "short"

        # RSI: current=65, previous=60 (no cross above 70)
        def rsi_side_effect(symbol, _period):
            return (65.0, 60.0)

        with patch.object(self.engine, '_get_rsi_with_previous', side_effect=rsi_side_effect), \
                patch.object(self.engine, '_get_current_price', return_value=200.0):
            opportunities = self.engine.identify_shorting_opportunities(
                results)

        self.assertEqual(len(opportunities), 0)

    def test_short_opportunity_excludes_existing_short(self):
        """Symbol with existing open short position should be excluded."""
        results = [self._result("AAPL")]
        results[0].direction = "short"
        results[0].rsi_lower = 30
        results[0].rsi_upper = 70

        # Add an existing open short position
        existing_short = self._position("AAPL")
        existing_short.side = "short"
        self.engine._positions_manager.positions = [existing_short]

        # RSI cross-above
        def rsi_side_effect(symbol, _period):
            return (75.0, 65.0)

        with patch.object(self.engine, '_get_rsi_with_previous', side_effect=rsi_side_effect), \
                patch.object(self.engine, '_get_current_price', return_value=200.0):
            opportunities = self.engine.identify_shorting_opportunities(
                results)

        self.assertEqual(len(opportunities), 0,
                         "Should exclude symbol with existing short position")

    @patch('trading_engine.data_provider')
    def test_calculate_short_position_sizes_respects_ratio(self, mock_data_provider):
        """Short position sizes respect max_short_long_ratio cap."""
        mock_data_provider.get_account_info.return_value = {
            'cash': 50000.0,
            'equity': 100000.0,
            'buying_power': 200000.0,
        }
        # Add existing short with $2000 notional (negative qty, as produced
        # by _place_order for shorts).
        existing_short = self._position("MSFT")
        existing_short.side = "short"
        existing_short.entry_price = 100.0
        existing_short.quantity = -20.0  # $2000 notional
        self.engine._positions_manager.positions = [existing_short]

        opp = TradingOpportunity(
            symbol="AAPL",
            current_rsi=75.0,
            target_rsi_lower=30,
            target_rsi_upper=70,
            rsi_period=14,
            backtest_return=0.15,
            alpha=0.05,
            win_rate=0.9,
            entry_price=200.0,
            stop_loss_price=210.0,
            take_profit_price=170.0,
            num_trades=10,
            direction="short",
        )

        with patch('trading_engine.globalConfig') as mock_cfg:
            mock_cfg.POSITION_SIZE_PCT = 0.1
            mock_cfg.MAX_SHORT_LONG_RATIO = 0.30
            mock_cfg.MAX_NEW_POSITIONS_PER_DAY = 2
            mock_cfg.MAX_POSITIONS = 10
            mock_cfg.MIN_CASH_PCT = 0.1

            allocations = self.engine.calculate_short_position_sizes([opp])

        # Max short notional = 100000 * 0.30 = 30000
        # Existing = 2000, available = 28000
        # Per-position = 28000, capped at position_size_pct = 10000
        # Shares = 10000 / 200 = 50
        self.assertEqual(len(allocations), 1)
        self.assertEqual(allocations[0][0].symbol, "AAPL")
        shares = allocations[0][1]
        notional = shares * 200.0
        self.assertLessEqual(
            notional, 10000.0, "Should respect position size cap")
        self.assertLessEqual(notional + 2000, 30000.0,
                             "Total short notional should respect cap")
        self.assertGreater(shares, 0)

    def test_calculate_todays_stop_loss_and_take_profit_long_underwater(self):
        """Fix #0: underwater long must never produce take-profit below stop-loss."""
        pos = self._position("AAPL")
        pos.entry_price = 100.0
        pos.current_price = 90.0  # underwater

        with patch.object(self.engine, '_fetch_ohlcv_once',
                          return_value=pd.DataFrame({'close': [100.0, 99.0, 98.0]})), \
                patch.object(self.engine, '_get_current_price', return_value=90.0), \
                patch('trading_engine.RSIStrategy.calculate_price_for_target_rsi',
                      return_value=97.0), \
                patch('trading_engine.globalConfig') as mock_cfg:
            mock_cfg.STOP_LOSS_PCT = 0.05
            mock_cfg.TAKE_PROFIT_PCT = 0.10
            stop, take = self.engine.calculate_todays_stop_loss_and_take_profit(
                pos)

        # stop anchored to entry*0.95 = 95.0; take must be above it (and above entry).
        self.assertGreater(take, stop, "take-profit must stay above stop-loss")
        self.assertGreater(take, pos.entry_price,
                           "take-profit must stay above entry for a long")

    def test_place_market_sell_order_short_covers_with_buy(self):
        """Fix #1: closing a short must BUY to cover, not SELL again."""
        self.engine.set_dry_run_mode(False)
        self.engine.trading_client = Mock()
        self.engine.trading_client.submit_order.return_value = Mock(
            id="order_cover_1")

        with patch.object(self.engine, '_make_unique_client_order_id',
                          return_value="AAPL-BUY-TEST"), \
                patch('trading_engine.storage.save_orders') as mock_save_orders:
            result = self.engine.place_market_sell_order(
                "AAPL", 10, "max_hold_days", side="short")

        self.assertTrue(result)
        submitted = self.engine.trading_client.submit_order.call_args[0][0]
        self.assertEqual(submitted.side, OrderSide.BUY)
        # Persisted order records a buy (cover), not a sell.
        saved = mock_save_orders.call_args[0][0][0]
        self.assertEqual(saved.side, "buy")

    def test_place_oco_close_order_refuses_inverted_long(self):
        """Fix #3: inverted long SL/TP must be refused before cancelling orders."""
        self.engine.set_dry_run_mode(False)
        self.engine.trading_client = Mock()

        # stop (110) above take-profit (90) is inverted for a long.
        result = self.engine.place_oco_close_order(
            "AAPL", 10, stop_loss_price=110.0, take_profit_price=90.0, side="long")

        self.assertFalse(result)
        self.engine.trading_client.get_orders.assert_not_called()
        self.engine.trading_client.submit_order.assert_not_called()

    def test_place_oco_close_order_refuses_inverted_short(self):
        """Fix #3: inverted short cover (cover above stop) must be refused."""
        self.engine.set_dry_run_mode(False)
        self.engine.trading_client = Mock()

        # cover (110) above stop (90) is inverted for a short.
        result = self.engine.place_oco_close_order(
            "AAPL", 10, stop_loss_price=90.0, take_profit_price=110.0, side="short")

        self.assertFalse(result)
        self.engine.trading_client.get_orders.assert_not_called()
        self.engine.trading_client.submit_order.assert_not_called()

    def test_place_short_order_dry_run_returns_true(self):
        """Dry run short order simulates success and does not open a position."""
        self.engine.set_dry_run_mode(True)
        opp = TradingOpportunity(
            symbol="AAPL",
            current_rsi=75.0,
            target_rsi_lower=30,
            target_rsi_upper=70,
            rsi_period=14,
            backtest_return=0.15,
            alpha=0.05,
            win_rate=0.9,
            entry_price=200.0,
            stop_loss_price=210.0,
            take_profit_price=170.0,
            num_trades=10,
            direction="short",
        )

        result = self.engine.place_short_order(opp, 5)
        self.assertTrue(result)
        self.engine._positions_manager.open_position.assert_not_called()

    def test_place_short_order_live_success_adds_position(self):
        """Live short order adds position with side='short'."""
        self.engine.set_dry_run_mode(False)
        self.engine.trading_client = Mock()
        self.engine.trading_client.submit_order.return_value = Mock(
            id="order_short_1")
        opp = TradingOpportunity(
            symbol="AAPL",
            current_rsi=75.0,
            target_rsi_lower=30,
            target_rsi_upper=70,
            rsi_period=14,
            backtest_return=0.15,
            alpha=0.05,
            win_rate=0.9,
            entry_price=200.0,
            stop_loss_price=210.0,
            take_profit_price=170.0,
            num_trades=10,
            direction="short",
        )

        with patch.object(self.engine, '_make_unique_client_order_id',
                          return_value="AAPL-SELL-TEST"), \
                patch.object(self.engine, '_wait_for_entry_fill',
                             return_value=(200.0, 5.0, 'filled')), \
                patch.object(self.engine, 'place_oco_close_order',
                             return_value=True), \
                patch('trading_engine.storage.save_orders') as mock_save_orders:
            result = self.engine.place_short_order(opp, 5)

        self.assertTrue(result)
        self.engine._positions_manager.open_position.assert_called_once()
        mock_save_orders.assert_called_once()
        # Verify the position was created with side="short"
        call_args = self.engine._positions_manager.open_position.call_args
        created_position = call_args[0][0]
        self.assertEqual(created_position.side, "short")
        self.assertEqual(created_position.client_order_id, "AAPL-SELL-TEST")
        self.assertEqual(created_position.order_id, "order_short_1")
        # Order ledger uses unsigned qty + explicit side (fix E).
        saved = mock_save_orders.call_args[0][0][0]
        self.assertEqual(saved.qty, 5.0, "order ledger qty must be unsigned")
        self.assertEqual(saved.side, "sell")

    def test_exit_opposite_position_no_conflict(self):
        """No exit when direction matches existing position."""
        existing = self._position("AAPL")
        self.engine._positions_manager.positions = [existing]

        result = self.engine._exit_opposite_position("AAPL", "long")
        self.assertFalse(result, "Should not exit when direction matches")

    def test_exit_opposite_position_exits_long(self):
        """Exit existing long when a short signal fires (no flip)."""
        existing = self._position("AAPL")
        self.engine._positions_manager.positions = [existing]
        self.engine.set_dry_run_mode(True)

        result = self.engine._exit_opposite_position("AAPL", "short")
        self.assertTrue(result, "Should exit conflicting long position")
        # Dry-run does not mutate position state.
        self.engine._positions_manager.close_position.assert_not_called()

    def test_exit_opposite_position_exits_short(self):
        """Exit existing short when a long signal fires (no flip)."""
        existing = self._position("AAPL")
        existing.side = "short"
        self.engine._positions_manager.positions = [existing]
        self.engine.set_dry_run_mode(True)

        result = self.engine._exit_opposite_position("AAPL", "long")
        self.assertTrue(result, "Should exit conflicting short position")
        # Dry-run does not mutate position state.
        self.engine._positions_manager.close_position.assert_not_called()

    def test_exit_opposite_position_uses_side_aware_close(self):
        """Exiting a short must close via BUY (cover), not SELL (fix B/C)."""
        existing = self._position("AAPL")
        existing.side = "short"
        existing.quantity = -10.0
        self.engine._positions_manager.positions = [existing]
        self.engine.set_dry_run_mode(False)

        with patch.object(self.engine, 'place_market_close_order',
                          return_value='order-1') as mock_close, \
                patch.object(self.engine, '_wait_for_order_fill',
                             return_value=None):
            result = self.engine._exit_opposite_position("AAPL", "long")

        self.assertTrue(result)
        mock_close.assert_called_once_with(
            "AAPL", 10, "opposite_signal", "short")
        self.engine._positions_manager.close_position.assert_called_once_with(
            "AAPL")

    def test_exit_opposite_position_fails_without_client_does_not_mark_closed(self):
        """Fix D: when broker close fails, don't mark the position closed."""
        existing = self._position("AAPL")
        self.engine._positions_manager.positions = [existing]
        self.engine.set_dry_run_mode(False)
        self.engine.trading_client = None

        result = self.engine._exit_opposite_position("AAPL", "short")
        self.assertFalse(result)
        self.engine._positions_manager.close_position.assert_not_called()

    def test_long_opportunity_does_not_exclude_existing_short(self):
        """A symbol held short still appears as a long opportunity (to be exited)."""
        results = [self._result("AAPL")]
        results[0].direction = "long"

        existing_short = self._position("AAPL")
        existing_short.side = "short"
        self.engine._positions_manager.positions = [existing_short]

        def rsi_side_effect(symbol, _period):
            return (25.0, 35.0)  # crossed below 30

        with patch.object(self.engine, '_get_rsi_with_previous', side_effect=rsi_side_effect), \
                patch.object(self.engine, '_get_current_price', return_value=150.0), \
                patch.object(self.engine, '_compute_rsi_take_profit', return_value=170.0):
            opportunities = self.engine.identify_buying_opportunities(results)

        self.assertEqual(len(opportunities), 1,
                         "existing short should not be excluded from long opportunities")

    def test_identify_purchases_exit_does_not_consume_position_slot(self):
        """Exits must not consume new-position slots (sizing sees only entries)."""
        existing_short = self._position("EXIT")
        existing_short.side = "short"
        self.engine._positions_manager.positions = [existing_short]

        exit_op = TradingOpportunity(
            symbol="EXIT", current_rsi=25.0, target_rsi_lower=30,
            target_rsi_upper=70, rsi_period=14, backtest_return=0.15,
            alpha=0.05, win_rate=0.9, entry_price=100.0,
            stop_loss_price=95.0, take_profit_price=110.0, num_trades=10,
        )
        entry_op = TradingOpportunity(
            symbol="NEW", current_rsi=24.0, target_rsi_lower=30,
            target_rsi_upper=70, rsi_period=14, backtest_return=0.2,
            alpha=0.1, win_rate=0.9, entry_price=50.0,
            stop_loss_price=47.5, take_profit_price=55.0, num_trades=10,
        )

        summary = {'opportunities_found': 0, 'new_positions': 0,
                   'orders_placed': 0, 'positions_exited': 0}

        with patch.object(self.engine, 'identify_buying_opportunities',
                          return_value=[exit_op, entry_op]), \
                patch.object(self.engine, '_exit_opposite_position',
                             return_value=True) as mock_exit, \
                patch.object(self.engine, 'calculate_position_sizes',
                             return_value=[(entry_op, 10)]) as mock_size, \
                patch.object(self.engine, 'place_buy_order', return_value=True):
            self.engine.identify_purchases(summary, [])

        # Sizing must only see the new entry, not the exit.
        sized_opps = mock_size.call_args[0][0]
        self.assertEqual([op.symbol for op in sized_opps], ["NEW"])
        mock_exit.assert_called_once_with("EXIT", "long")
        self.assertEqual(summary['positions_exited'], 1)
        self.assertEqual(summary['new_positions'], 1)

    def test_identify_and_execute_shorts_exit_does_not_consume_position_slot(self):
        """Short exits must not consume new-position slots."""
        existing_long = self._position("EXIT")
        existing_long.side = "long"
        self.engine._positions_manager.positions = [existing_long]
        exit_op = TradingOpportunity(
            symbol="EXIT", current_rsi=75.0, target_rsi_lower=30,
            target_rsi_upper=70, rsi_period=14, backtest_return=0.15,
            alpha=0.05, win_rate=0.9, entry_price=100.0,
            stop_loss_price=105.0, take_profit_price=90.0, num_trades=10,
            direction="short",
        )
        entry_op = TradingOpportunity(
            symbol="NEW", current_rsi=76.0, target_rsi_lower=30,
            target_rsi_upper=70, rsi_period=14, backtest_return=0.2,
            alpha=0.1, win_rate=0.9, entry_price=50.0,
            stop_loss_price=52.5, take_profit_price=45.0, num_trades=10,
            direction="short",
        )

        summary = {'opportunities_found': 0, 'new_positions': 0,
                   'orders_placed': 0, 'positions_exited': 0}

        with patch.object(self.engine, 'identify_shorting_opportunities',
                          return_value=[exit_op, entry_op]), \
                patch.object(self.engine, '_is_shortable',
                             return_value=True), \
                patch.object(self.engine, '_exit_opposite_position',
                             return_value=True) as mock_exit, \
                patch.object(self.engine, 'calculate_short_position_sizes',
                             return_value=[(entry_op, 10)]) as mock_size, \
                patch.object(self.engine, 'place_short_order', return_value=True):
            self.engine.identify_and_execute_shorts(summary, [])

        sized_opps = mock_size.call_args[0][0]
        self.assertEqual([op.symbol for op in sized_opps], ["NEW"])
        mock_exit.assert_called_once_with("EXIT", "short")
        self.assertEqual(summary['positions_exited'], 1)
        self.assertEqual(summary['new_positions'], 1)


class TestOcoQtyReleaseHandling(unittest.TestCase):
    """Covers the cancel → await-qty-release → submit flow for OCO orders.

    Regression guard for the chronic Alpaca 40310000 "insufficient qty
    available for order" failure, where cancelling a protective order and
    immediately resubmitting left positions with no protective orders.
    """

    def setUp(self):
        with patch('trading_engine.data_provider'):
            self.engine = TradingEngine()
        self.client = Mock()
        self.engine.trading_client = self.client

    # -- helpers ----------------------------------------------------------

    @staticmethod
    def _order(symbol='AAPL', order_id='ord-1', status='canceled'):
        o = Mock()
        o.symbol = symbol
        o.id = order_id
        o.status = status
        return o

    # -- _is_insufficient_qty_error ---------------------------------------

    def test_detects_insufficient_qty_by_message(self):
        err = Exception(
            '{"available":"0","code":40310000,"message":'
            '"insufficient qty available for order (requested: 27, available: 0)"}')
        self.assertTrue(_is_insufficient_qty_error(err))

    def test_detects_insufficient_qty_by_code_attribute(self):
        err = Exception('rejected')
        err.code = '40310000'
        self.assertTrue(_is_insufficient_qty_error(err))

    def test_ignores_unrelated_errors(self):
        self.assertFalse(_is_insufficient_qty_error(ValueError('bad request')))

    # -- cancel ------------------------------------------------------------

    def test_cancel_only_targets_matching_symbol(self):
        self.client.get_orders.return_value = [
            self._order('AAPL', 'a1', 'accepted'),
            self._order('MSFT', 'm1', 'accepted'),
            self._order('AAPL', 'a2', 'accepted'),
        ]
        ids = self.engine._cancel_open_orders_for_symbol('AAPL')
        self.assertEqual(ids, ['a1', 'a2'])
        self.client.cancel_order_by_id.assert_any_call('a1')
        self.client.cancel_order_by_id.assert_any_call('a2')
        self.assertEqual(self.client.cancel_order_by_id.call_count, 2)

    def test_cancel_skips_terminal_orders(self):
        """Filled/cancelled orders must not be re-cancelled."""
        self.client.get_orders.return_value = [
            self._order('AAPL', 'a1', 'filled'),
            self._order('AAPL', 'a2', 'canceled'),
            self._order('AAPL', 'a3', 'accepted'),
        ]
        ids = self.engine._cancel_open_orders_for_symbol('AAPL')
        self.assertEqual(ids, ['a3'])

    def test_active_orders_queries_all_statuses(self):
        """Must use QueryOrderStatus.ALL — OPEN omits `held` orders."""
        self.client.get_orders.return_value = []
        self.engine._get_active_orders_for_symbol('AAPL')
        from alpaca.trading.enums import QueryOrderStatus
        req = self.client.get_orders.call_args.kwargs['filter']
        self.assertEqual(req.status, QueryOrderStatus.ALL)

    def test_cancel_returns_empty_without_client(self):
        self.engine.trading_client = None
        self.assertEqual(
            self.engine._cancel_open_orders_for_symbol('AAPL'), [])

    # -- wait for cancel ---------------------------------------------------

    def test_wait_for_orders_cancelled_true_when_terminal(self):
        self.client.get_order_by_id.return_value = self._order(
            status='canceled')
        self.assertTrue(
            self.engine._wait_for_orders_cancelled(['a1'], timeout=1.0))

    def test_wait_for_orders_cancelled_false_on_timeout(self):
        # 'pending_cancel' still holds the shares → must not be treated as done
        self.client.get_order_by_id.return_value = self._order(
            status='pending_cancel')
        with patch('trading_engine.time.sleep'):
            self.assertFalse(self.engine._wait_for_orders_cancelled(
                ['a1'], timeout=0.05, poll_interval=0.01))

    # -- wait for qty available -------------------------------------------

    def test_wait_for_qty_available_true_when_enough(self):
        pos = Mock()
        pos.qty_available = 96.0
        self.client.get_open_position.return_value = pos
        self.assertTrue(self.engine._wait_for_position_qty_available(
            'AAPL', 96, timeout=1.0))

    def test_wait_for_qty_available_false_when_none(self):
        self.client.get_open_position.side_effect = Exception('not found')
        with patch('trading_engine.time.sleep'):
            self.assertFalse(self.engine._wait_for_position_qty_available(
                'AAPL', 96, timeout=0.05, poll_interval=0.01))

    # -- submit retry ------------------------------------------------------

    def test_submit_retries_after_insufficient_qty(self):
        err = Exception('insufficient qty available for order')
        self.client.submit_order.side_effect = [err, Mock()]
        with patch.object(self.engine, '_wait_for_position_qty_available',
                          return_value=True) as mock_wait, \
                patch('trading_engine.time.sleep'):
            self.engine._submit_oco_with_retry(Mock(), 'AAPL', 27)
        self.assertEqual(self.client.submit_order.call_count, 2)
        mock_wait.assert_called_once()

    def test_submit_reraises_non_qty_error_immediately(self):
        self.client.submit_order.side_effect = ValueError('bad request')
        with self.assertRaises(ValueError):
            self.engine._submit_oco_with_retry(Mock(), 'AAPL', 27)
        self.assertEqual(self.client.submit_order.call_count, 1)

    def test_submit_raises_after_exhausting_attempts(self):
        self.client.submit_order.side_effect = Exception(
            'insufficient qty available for order')
        with patch.object(self.engine, '_wait_for_position_qty_available',
                          return_value=False), \
                patch('trading_engine.time.sleep'):
            with self.assertRaises(Exception):
                self.engine._submit_oco_with_retry(
                    Mock(), 'AAPL', 27, attempts=3)
        self.assertEqual(self.client.submit_order.call_count, 3)

    # -- end-to-end wiring -------------------------------------------------

    def test_place_oco_awaits_release_before_submitting(self):
        """place_oco_close_order must wait for both cancel + qty release."""
        self.client.get_orders.return_value = [
            self._order('AAPL', 'a1', 'accepted')]
        with patch.object(self.engine, '_get_current_price', return_value=100.0), \
                patch.object(self.engine, '_make_unique_client_order_id',
                             return_value='cid-1'), \
                patch.object(self.engine, '_wait_for_orders_cancelled',
                             return_value=True) as mock_wait_cancel, \
                patch.object(self.engine, '_wait_for_position_qty_available',
                             return_value=True) as mock_wait_qty, \
                patch.object(self.engine, '_submit_oco_with_retry',
                             return_value=Mock()) as mock_submit, \
                patch('trading_engine.storage'):
            ok = self.engine.place_oco_close_order(
                'AAPL', 10, 95.0, 110.0, side='long')

        self.assertTrue(ok)
        self.client.cancel_order_by_id.assert_called_once_with('a1')
        mock_wait_cancel.assert_called_once_with(['a1'])
        mock_wait_qty.assert_called_once_with('AAPL', 10)
        mock_submit.assert_called_once()

    def test_place_oco_skips_refresh_when_order_is_held(self):
        """A `held` protective order must NOT be cancelled.

        Cancelling a held (market-closed) order does not release the shares, so
        the replacement would be rejected and the position would be left with
        no protection. The refresh must be skipped, keeping existing cover.
        """
        held = self._order('AAPL', 'held-1', 'held')
        self.client.get_orders.return_value = [held]
        # Shares are still reserved by the held order
        pos = Mock()
        pos.qty_available = 0.0
        self.client.get_open_position.return_value = pos

        with patch.object(self.engine, '_get_current_price', return_value=100.0), \
                patch.object(self.engine, '_submit_oco_with_retry') as mock_submit, \
                patch('trading_engine.is_regular_trading_hours', return_value=False), \
                patch('trading_engine.time.sleep'):
            ok = self.engine.place_oco_close_order(
                'AAPL', 10, 95.0, 110.0, side='long')

        self.assertFalse(ok)
        self.client.cancel_order_by_id.assert_not_called()
        mock_submit.assert_not_called()

    def test_place_oco_skips_refresh_when_cancel_already_pending(self):
        """A `pending_cancel` order must not be cancelled again (42210000)."""
        pending = self._order('AAPL', 'pc-1', 'pending_cancel')
        self.client.get_orders.return_value = [pending]
        pos = Mock()
        pos.qty_available = 0.0
        self.client.get_open_position.return_value = pos

        with patch.object(self.engine, '_get_current_price', return_value=100.0), \
                patch.object(self.engine, '_submit_oco_with_retry') as mock_submit, \
                patch('trading_engine.time.sleep'):
            ok = self.engine.place_oco_close_order(
                'AAPL', 10, 95.0, 110.0, side='long')

        self.assertFalse(ok)
        self.client.cancel_order_by_id.assert_not_called()
        mock_submit.assert_not_called()

    def test_place_oco_submits_without_cancel_when_shares_free(self):
        """When no order reserves the shares, submit directly (no cancel)."""
        pos = Mock()
        pos.qty_available = 10.0
        self.client.get_open_position.return_value = pos
        self.client.get_orders.return_value = []

        with patch.object(self.engine, '_get_current_price', return_value=100.0), \
                patch.object(self.engine, '_make_unique_client_order_id',
                             return_value='cid-2'), \
                patch.object(self.engine, '_wait_for_orders_cancelled') as mock_wait_cancel, \
                patch.object(self.engine, '_submit_oco_with_retry',
                             return_value=Mock()) as mock_submit, \
                patch('trading_engine.storage'):
            ok = self.engine.place_oco_close_order(
                'AAPL', 10, 95.0, 110.0, side='long')

        self.assertTrue(ok)
        self.client.cancel_order_by_id.assert_not_called()
        mock_wait_cancel.assert_not_called()
        mock_submit.assert_called_once()

    def test_place_oco_aborts_when_cancel_never_settles(self):
        """If a cancel never releases qty, do NOT resubmit (keep protection)."""
        self.client.get_orders.return_value = [
            self._order('AAPL', 'a1', 'accepted')]
        pos = Mock()
        pos.qty_available = 0.0
        self.client.get_open_position.return_value = pos

        with patch.object(self.engine, '_get_current_price', return_value=100.0), \
                patch.object(self.engine, '_wait_for_orders_cancelled',
                             return_value=False), \
                patch.object(self.engine, '_submit_oco_with_retry') as mock_submit, \
                patch('trading_engine.time.sleep'):
            ok = self.engine.place_oco_close_order(
                'AAPL', 10, 95.0, 110.0, side='long')

        self.assertFalse(ok)
        mock_submit.assert_not_called()


class TestBreachedStopHandling(unittest.TestCase):
    """A stop anchored to entry price can already be breached when a position
    has moved past STOP_LOSS_PCT. Such positions must be exited at market
    instead of submitting a stop that is already live (which makes Alpaca drop
    the OCO take-profit leg and lets the position run past its risk limit)."""

    def setUp(self):
        with patch('trading_engine.data_provider'):
            self.engine = TradingEngine()
        self.engine._positions_manager = Mock()
        self.engine._positions_manager.close_position = Mock()
        self.engine.dry_run = False
        self.engine.ENTRY_FILL_WAIT_SECONDS = 0

    def _summary(self):
        return {
            'orders_placed': 0, 'positions_exited': 0, 'new_positions': 0,
            'opportunities_found': 0, 'errors': [], 'orders': [],
            'dry_run': False,
        }

    def _position(self, symbol="CRCO", side="long", entry=15.97, qty=52.0):
        return Position(
            symbol=symbol, quantity=qty if side == "long" else -qty,
            entry_price=entry, current_price=entry, current_rsi=40.0,
            entry_date=datetime.now() - timedelta(days=2), alpha=0.1,
            rsi_period=14, rsi_lower=30, rsi_upper=70,
            stop_loss_price=entry * 0.95, take_profit_price=entry * 1.15,
            closed=False,
        )

    # -- _is_stop_breached -------------------------------------------------

    def test_long_stop_breached_when_price_below_stop(self):
        self.assertTrue(TradingEngine._is_stop_breached("long", 15.17, 13.70))

    def test_long_stop_breached_at_exact_stop(self):
        self.assertTrue(TradingEngine._is_stop_breached("long", 15.17, 15.17))

    def test_long_stop_healthy_when_price_above_stop(self):
        self.assertFalse(TradingEngine._is_stop_breached("long", 15.17, 16.00))

    def test_short_stop_breached_when_price_above_stop(self):
        self.assertTrue(TradingEngine._is_stop_breached("short", 28.04, 29.00))

    def test_short_stop_healthy_when_price_below_stop(self):
        self.assertFalse(TradingEngine._is_stop_breached("short", 28.04, 26.00))

    def test_unknown_prices_are_not_breached(self):
        """A missing quote must never trigger an unintended liquidation."""
        self.assertFalse(TradingEngine._is_stop_breached("long", None, 10.0))
        self.assertFalse(TradingEngine._is_stop_breached("long", 10.0, None))
        self.assertFalse(TradingEngine._is_stop_breached("long", "x", 10.0))
        self.assertFalse(TradingEngine._is_stop_breached("long", 10.0, object()))

    # -- update_portfolio_orders integration -------------------------------

    def test_breached_stop_force_closes_instead_of_placing_oco(self):
        pos = self._position()
        summary = self._summary()

        with patch.object(self.engine,
                          'calculate_todays_stop_loss_and_take_profit',
                          return_value=(15.17, 18.36)), \
                patch.object(self.engine, '_get_current_price',
                             return_value=13.70), \
                patch.object(self.engine, 'place_oco_close_order') as mock_oco, \
                patch.object(self.engine, 'close_position_at_market',
                             return_value=True) as mock_market, \
                patch.object(self.engine, '_release_shares_for_exit',
                             return_value=True):
            out = self.engine.update_portfolio_orders(summary, [pos])

        mock_market.assert_called_once()
        mock_oco.assert_not_called()
        self.assertEqual(out['positions_exited'], 1)
        self.assertEqual(out['orders_placed'], 0)
        # The real method is patched here, so assert it received the breach
        # reason (exit_reason/close_position are covered by the end-to-end
        # tests of close_position_at_market below).
        self.assertEqual(mock_market.call_args[0][1], "stop_loss_breached")

    def test_breached_stop_records_exit_order_event(self):
        pos = self._position()
        summary = self._summary()

        with patch.object(self.engine,
                          'calculate_todays_stop_loss_and_take_profit',
                          return_value=(15.17, 18.36)), \
                patch.object(self.engine, '_get_current_price',
                             return_value=13.70), \
                patch.object(self.engine, 'close_position_at_market',
                             return_value=True), \
                patch.object(self.engine, '_release_shares_for_exit',
                             return_value=True):
            self.engine.update_portfolio_orders(summary, [pos])

        self.assertEqual(len(summary['orders']), 1)
        self.assertEqual(summary['orders'][0]['reason'], 'stop_loss_breached')
        self.assertEqual(summary['orders'][0]['action'], 'CLOSE')

    def test_healthy_stop_still_places_oco(self):
        pos = self._position()
        summary = self._summary()

        with patch.object(self.engine,
                          'calculate_todays_stop_loss_and_take_profit',
                          return_value=(15.17, 18.36)), \
                patch.object(self.engine, '_get_current_price',
                             return_value=16.50), \
                patch.object(self.engine, 'place_oco_close_order',
                             return_value=True) as mock_oco, \
                patch.object(self.engine, 'close_position_at_market') as mock_market:
            out = self.engine.update_portfolio_orders(summary, [pos])

        mock_oco.assert_called_once()
        mock_market.assert_not_called()
        self.assertEqual(out['orders_placed'], 1)
        self.assertEqual(out['positions_exited'], 0)

    def test_oco_success_persists_new_sl_tp(self):
        """On broker acceptance the recomputed levels become the stored ones."""
        pos = self._position()
        summary = self._summary()

        with patch.object(self.engine,
                          'calculate_todays_stop_loss_and_take_profit',
                          return_value=(15.17, 18.36)), \
                patch.object(self.engine, '_get_current_price',
                             return_value=16.50), \
                patch.object(self.engine, 'place_oco_close_order',
                             return_value=True):
            out = self.engine.update_portfolio_orders(summary, [pos])

        self.assertEqual(pos.stop_loss_price, 15.17)
        self.assertEqual(pos.take_profit_price, 18.36)
        self.assertEqual(out['orders_placed'], 1)

    def test_oco_failure_keeps_stored_sl_tp(self):
        """A rejected/skipped OCO must not leave storage advertising new levels."""
        pos = self._position()
        original_stop, original_take = (
            pos.stop_loss_price, pos.take_profit_price)
        summary = self._summary()

        with patch.object(self.engine,
                          'calculate_todays_stop_loss_and_take_profit',
                          return_value=(15.17, 18.36)), \
                patch.object(self.engine, '_get_current_price',
                             return_value=16.50), \
                patch.object(self.engine, 'place_oco_close_order',
                             return_value=False):
            out = self.engine.update_portfolio_orders(summary, [pos])

        self.assertEqual(pos.stop_loss_price, original_stop)
        self.assertEqual(pos.take_profit_price, original_take)
        self.assertEqual(out['orders_placed'], 0)

    def test_breached_stop_is_not_closed_when_quote_unavailable(self):
        """Unknown price => no breach => normal OCO path (no liquidation)."""
        pos = self._position()
        summary = self._summary()

        with patch.object(self.engine,
                          'calculate_todays_stop_loss_and_take_profit',
                          return_value=(15.17, 18.36)), \
                patch.object(self.engine, '_get_current_price',
                             return_value=None), \
                patch.object(self.engine, 'place_oco_close_order',
                             return_value=True) as mock_oco, \
                patch.object(self.engine, 'close_position_at_market') as mock_market:
            self.engine.update_portfolio_orders(summary, [pos])

        mock_oco.assert_called_once()
        mock_market.assert_not_called()

    def test_force_close_skipped_when_market_order_fails(self):
        pos = self._position()
        summary = self._summary()

        with patch.object(self.engine, 'close_position_at_market',
                          return_value=False), \
                patch.object(self.engine, '_release_shares_for_exit',
                             return_value=True):
            ok = self.engine._force_close_position(
                summary, pos, "stop_loss_breached")

        self.assertFalse(ok)
        self.assertEqual(summary['positions_exited'], 0)
        self.engine._positions_manager.close_position.assert_not_called()

    # -- _release_shares_for_exit ------------------------------------------

    def test_release_cancels_blocking_orders(self):
        client = Mock()
        self.engine.trading_client = client
        blocking = Mock()
        blocking.symbol = "CRCO"
        blocking.id = "ord-1"
        blocking.status = "new"
        client.get_orders.return_value = [blocking]
        client.get_open_position.return_value = Mock(qty_available=52.0)

        with patch.object(self.engine, '_wait_for_orders_cancelled',
                          return_value=True), \
                patch.object(self.engine, '_wait_for_position_qty_available',
                             return_value=True):
            self.engine._release_shares_for_exit("CRCO", 52.0)

        client.cancel_order_by_id.assert_called_once_with("ord-1")

    def test_release_is_noop_when_nothing_blocks(self):
        client = Mock()
        self.engine.trading_client = client
        client.get_orders.return_value = []

        self.engine._release_shares_for_exit("CRCO", 52.0)

        client.cancel_order_by_id.assert_not_called()

    def test_release_does_not_cancel_in_dry_run(self):
        client = Mock()
        self.engine.trading_client = client
        self.engine.dry_run = True

        self.engine._release_shares_for_exit("CRCO", 52.0)

        client.get_orders.assert_not_called()
        client.cancel_order_by_id.assert_not_called()


class TestExitFillAccuracy(unittest.TestCase):
    """Realized returns must use the broker's actual fill price.

    Regression: market exits recorded a *heuristic* price (the OCO stop/target)
    because the fill was not yet visible ~230ms after submission. CRCO actually
    filled at $14.19 but was recorded at the $15.17 stop -> -4.99% reported
    instead of the true -11.13%.
    """

    def setUp(self):
        with patch('trading_engine.data_provider'):
            self.engine = TradingEngine()
        self.engine._positions_manager = Mock()
        self.engine._positions_manager.close_position = Mock()
        self.engine.dry_run = False

    def _position(self, symbol="CRCO", side="long", qty=52.0):
        # `side` is derived from the quantity sign by Position.__post_init__.
        return Position(
            symbol=symbol, quantity=qty if side == "long" else -qty,
            entry_price=15.966538, current_price=14.19, current_rsi=40.0,
            entry_date=datetime.now() - timedelta(days=2), alpha=0.1,
            rsi_period=14, rsi_lower=30, rsi_upper=70,
            closed=False,
        )

    @staticmethod
    def _fill_order(price=14.19, status='filled'):
        o = Mock()
        o.status = status
        o.filled_avg_price = price
        return o

    # -- place_market_close_order / bool wrapper ---------------------------

    def test_place_market_close_order_returns_order_id(self):
        client = Mock()
        client.submit_order.return_value = Mock(id='ord-9')
        self.engine.trading_client = client
        with patch.object(self.engine, '_make_unique_client_order_id',
                          return_value='cid-9'), \
                patch('trading_engine.storage'):
            order_id = self.engine.place_market_close_order("AAPL", 10)

        self.assertEqual(order_id, 'ord-9')

    def test_place_market_close_order_returns_none_on_failure(self):
        self.engine.trading_client = None
        self.assertIsNone(
            self.engine.place_market_close_order("AAPL", 10))

    def test_bool_wrapper_still_returns_true(self):
        """The public bool contract must be preserved (integration test relies
        on `sell_ok is True`)."""
        with patch.object(self.engine, 'place_market_close_order',
                          return_value='ord-1'):
            self.assertIs(self.engine.place_market_sell_order("AAPL", 10), True)

    def test_bool_wrapper_false_when_no_order(self):
        with patch.object(self.engine, 'place_market_close_order',
                          return_value=None):
            self.assertIs(
                self.engine.place_market_sell_order("AAPL", 10), False)

    # -- _wait_for_order_fill ---------------------------------------------

    def test_wait_for_order_fill_returns_price(self):
        client = Mock()
        client.get_order_by_id.return_value = self._fill_order(14.19)
        self.engine.trading_client = client
        self.assertEqual(self.engine._wait_for_order_fill('ord-1'), 14.19)

    def test_wait_for_order_fill_polls_until_filled(self):
        client = Mock()
        partial = self._fill_order(None, status='accepted')
        filled = self._fill_order(14.19)
        client.get_order_by_id.side_effect = [partial, filled]
        self.engine.trading_client = client
        with patch('trading_engine.time.sleep'):
            self.assertEqual(self.engine._wait_for_order_fill('ord-1'), 14.19)

    def test_wait_for_order_fill_none_when_never_fills(self):
        client = Mock()
        client.get_order_by_id.return_value = self._fill_order(
            None, status='accepted')
        self.engine.trading_client = client
        with patch('trading_engine.time.sleep'):
            self.assertIsNone(
                self.engine._wait_for_order_fill('ord-1', timeout=0.05,
                                                 poll_interval=0.01))

    def test_wait_for_order_fill_none_when_order_cancelled(self):
        client = Mock()
        client.get_order_by_id.return_value = self._fill_order(
            14.19, status='canceled')
        self.engine.trading_client = client
        self.assertIsNone(self.engine._wait_for_order_fill('ord-1'))

    def test_wait_for_order_fill_none_without_order_id(self):
        self.assertIsNone(self.engine._wait_for_order_fill(None))

    def test_wait_for_order_fill_none_in_dry_run(self):
        self.engine.dry_run = True
        self.assertIsNone(self.engine._wait_for_order_fill('ord-1'))

    # -- close_position_at_market -----------------------------------------

    def test_close_uses_confirmed_fill_price(self):
        pos = self._position()
        with patch.object(self.engine, 'place_market_close_order',
                          return_value='ord-1'), \
                patch.object(self.engine, '_wait_for_order_fill_status',
                             return_value=(14.19, 'filled')):
            self.engine.close_position_at_market(pos, "stop_loss_breached")

        # The real fill (14.19) must be handed to close_position, NOT a
        # heuristic stop price (15.17).
        self.engine._positions_manager.close_position.assert_called_once_with(
            "CRCO", exit_price=14.19)
        self.assertEqual(pos.exit_reason, "stop_loss_breached")

    def test_close_falls_back_when_fill_unavailable(self):
        """A missing fill must not lose the exit — fall back to the heuristic."""
        pos = self._position()
        with patch.object(self.engine, 'place_market_close_order',
                          return_value='ord-1'), \
                patch.object(self.engine, '_wait_for_order_fill_status',
                             return_value=(None, 'new')):
            ok = self.engine.close_position_at_market(pos, "stop_loss_breached")

        self.assertTrue(ok)
        self.engine._positions_manager.close_position.assert_called_once_with(
            "CRCO")

    def test_close_not_marked_closed_when_order_rejected(self):
        """A rejected/canceled close leaves the position open."""
        for status in ('rejected', 'canceled', 'expired'):
            pos = self._position()
            self.engine._positions_manager.close_position.reset_mock()
            with patch.object(self.engine, 'place_market_close_order',
                              return_value='ord-1'), \
                    patch.object(self.engine, '_wait_for_order_fill_status',
                                 return_value=(None, status)):
                ok = self.engine.close_position_at_market(
                    pos, "stop_loss_breached")
            self.assertFalse(ok, status)
            self.engine._positions_manager.close_position.assert_not_called()

    def test_close_returns_false_when_order_not_placed(self):
        pos = self._position()
        with patch.object(self.engine, 'place_market_close_order',
                          return_value=None):
            ok = self.engine.close_position_at_market(pos, "stop_loss_breached")

        self.assertFalse(ok)
        self.engine._positions_manager.close_position.assert_not_called()

    def test_close_dry_run_does_not_mark_closed(self):
        self.engine.dry_run = True
        pos = self._position()
        with patch.object(self.engine, 'place_market_close_order',
                          return_value='dry-run-CRCO'):
            ok = self.engine.close_position_at_market(pos, "stop_loss_breached")

        self.assertTrue(ok)
        self.engine._positions_manager.close_position.assert_not_called()


class TestAuditFixes(unittest.TestCase):
    """Regression tests for the audit findings (see commit message)."""

    def setUp(self):
        with patch('trading_engine.data_provider'):
            self.engine = TradingEngine()
        self.engine._positions_manager = Mock()
        self.engine._positions_manager.positions = []
        self.engine._positions_manager.open_position = Mock()
        self.engine._positions_manager.close_position = Mock()
        self.engine.ENTRY_FILL_WAIT_SECONDS = 0
        self.engine.dry_run = False
        # These are order-mechanics tests; RTH enforcement is covered elsewhere.
        self.engine.enforce_rth_entries = False

    def _summary(self):
        return {
            'opportunities_found': 0, 'new_positions': 0,
            'orders_placed': 0, 'positions_exited': 0,
            'errors': [], 'orders': [],
        }

    def _opp(self, symbol="AAPL", price=100.0):
        return TradingOpportunity(
            symbol=symbol, current_rsi=0.0, target_rsi_lower=0,
            target_rsi_upper=0, rsi_period=14, backtest_return=0.2,
            alpha=0.05, win_rate=0.9, entry_price=price,
            stop_loss_price=price * 0.95, take_profit_price=price * 1.1,
            num_trades=10, direction="long",
        )

    # -- shortability -------------------------------------------------------

    def test_is_shortable_false_is_respected(self):
        with patch('trading_engine.data_provider') as dp:
            dp.get_asset_shortable.return_value = False
            self.assertFalse(self.engine._is_shortable("QETH"))

    def test_is_shortable_true(self):
        with patch('trading_engine.data_provider') as dp:
            dp.get_asset_shortable.return_value = True
            self.assertTrue(self.engine._is_shortable("AAPL"))

    def test_unknown_shortability_does_not_block(self):
        """A metadata hiccup must not silently disable short selling."""
        with patch('trading_engine.data_provider') as dp:
            dp.get_asset_shortable.return_value = None
            self.assertTrue(self.engine._is_shortable("AAPL"))

    def test_is_shortable_survives_lookup_error(self):
        with patch('trading_engine.data_provider') as dp:
            dp.get_asset_shortable.side_effect = RuntimeError("api down")
            self.assertTrue(self.engine._is_shortable("AAPL"))

    def test_non_shortable_symbol_is_dropped_before_sizing(self):
        """The regression: a non-shortable symbol was sized then rejected."""
        non_shortable = self._opp("QETH", price=25.61)
        summary = self._summary()

        with patch.object(self.engine, 'identify_shorting_opportunities',
                          return_value=[non_shortable]), \
                patch.object(self.engine, '_is_shortable',
                             return_value=False), \
                patch.object(self.engine, 'calculate_short_position_sizes',
                             return_value=[]) as mock_size, \
                patch.object(self.engine, 'place_short_order') as mock_place:
            self.engine.identify_and_execute_shorts(summary, [])

        # Never offered to the sizer, and never submitted.
        self.assertEqual(mock_size.call_args[0][0], [])
        mock_place.assert_not_called()
        self.assertEqual(summary['orders_placed'], 0)

    def test_shortable_symbol_still_proceeds(self):
        op = self._opp("AAPL")
        summary = self._summary()

        with patch.object(self.engine, 'identify_shorting_opportunities',
                          return_value=[op]), \
                patch.object(self.engine, '_is_shortable', return_value=True), \
                patch.object(self.engine, 'calculate_short_position_sizes',
                             return_value=[(op, 10)]), \
                patch.object(self.engine, 'place_short_order',
                             return_value=True):
            self.engine.identify_and_execute_shorts(summary, [])

        self.assertEqual(summary['orders_placed'], 1)

    # -- order failures are surfaced ---------------------------------------

    def test_failed_short_is_recorded_in_errors(self):
        """A rejected order must not leave the session looking clean."""
        op = self._opp("AAPL")
        summary = self._summary()
        self.engine._last_order_error = "Error placing SHORT order for AAPL: boom"

        with patch.object(self.engine, 'identify_shorting_opportunities',
                          return_value=[op]), \
                patch.object(self.engine, '_is_shortable', return_value=True), \
                patch.object(self.engine, 'calculate_short_position_sizes',
                             return_value=[(op, 10)]), \
                patch.object(self.engine, 'place_short_order',
                             return_value=False):
            self.engine.identify_and_execute_shorts(summary, [])

        self.assertEqual(len(summary['errors']), 1)
        self.assertIn("boom", summary['errors'][0])
        self.assertEqual(summary['orders_placed'], 0)

    def test_failed_buy_is_recorded_in_errors(self):
        op = self._opp("AAPL")
        summary = self._summary()
        self.engine._last_order_error = "Error placing buy order for AAPL: nope"

        with patch.object(self.engine, 'identify_buying_opportunities',
                          return_value=[op]), \
                patch.object(self.engine, 'calculate_position_sizes',
                             return_value=[(op, 10)]), \
                patch.object(self.engine, 'place_buy_order', return_value=False):
            self.engine.identify_purchases(summary, [])

        self.assertEqual(len(summary['errors']), 1)
        self.assertIn("nope", summary['errors'][0])

    def test_record_order_failure_falls_back_without_detail(self):
        summary = self._summary()
        self.engine._last_order_error = None
        self.engine._record_order_failure(summary, "AAPL")
        self.assertEqual(len(summary['errors']), 1)
        self.assertIn("AAPL", summary['errors'][0])

    def test_stale_error_is_replaced_by_the_current_failure(self):
        """An attempt must report its own failure, not a previous one."""
        self.engine._last_order_error = "old failure"
        self.engine.trading_client = None  # forces the early-failure path

        self.assertFalse(self.engine.place_buy_order(self._opp(), 1))

        self.assertIsNotNone(self.engine._last_order_error)
        self.assertNotIn("old failure", self.engine._last_order_error)
        self.assertIn("trading client", self.engine._last_order_error.lower())

    # -- entry price from the real fill ------------------------------------

    def test_entry_price_uses_confirmed_fill(self):
        """Recorded entry price must be the broker fill, not the estimate."""
        self.engine.trading_client = Mock()
        self.engine.trading_client.submit_order.return_value = Mock(id="o1")
        op = self._opp("AAPL", price=100.0)  # heuristic estimate

        with patch.object(self.engine, '_make_unique_client_order_id',
                          return_value="cid-1"), \
                patch.object(self.engine, '_wait_for_entry_fill',
                             return_value=(101.37, 10.0, 'filled')), \
                patch.object(self.engine, 'place_oco_close_order',
                             return_value=True), \
                patch('trading_engine.storage'):
            self.assertTrue(self.engine.place_buy_order(op, 10))

        recorded = self.engine._positions_manager.open_position.call_args[0][0]
        self.assertEqual(recorded.entry_price, 101.37)
        self.assertEqual(recorded.current_price, 101.37)

    def test_entry_price_falls_back_to_estimate(self):
        self.engine.trading_client = Mock()
        self.engine.trading_client.submit_order.return_value = Mock(id="o1")
        op = self._opp("AAPL", price=100.0)

        with patch.object(self.engine, '_make_unique_client_order_id',
                          return_value="cid-1"), \
                patch.object(self.engine, '_wait_for_entry_fill',
                             return_value=(None, None, 'new')), \
                patch('trading_engine.storage'):
            self.engine.trading_client.get_order_by_id.return_value = \
                SimpleNamespace(status='canceled', filled_qty='0',
                                filled_avg_price=None)
            # Unconfirmed and unfilled: nothing is recorded at the estimate.
            self.assertFalse(self.engine.place_buy_order(op, 10))

        self.engine._positions_manager.open_position.assert_not_called()

    def test_entry_position_entry_date_is_tz_aware(self):
        """entry_date feeds a TIMESTAMPTZ column; naive local time shifts it."""
        self.engine.trading_client = Mock()
        self.engine.trading_client.submit_order.return_value = Mock(id="o1")

        with patch.object(self.engine, '_make_unique_client_order_id',
                          return_value="cid-1"), \
                patch.object(self.engine, '_wait_for_entry_fill',
                             return_value=(100.0, 10.0, 'filled')), \
                patch.object(self.engine, 'place_oco_close_order',
                             return_value=True), \
                patch('trading_engine.storage'):
            self.engine.place_buy_order(self._opp(), 10)

        recorded = self.engine._positions_manager.open_position.call_args[0][0]
        self.assertIsNotNone(recorded.entry_date.tzinfo)
        self.assertEqual(recorded.entry_date.utcoffset(), timedelta(0))

    # -- cash guard --------------------------------------------------------

    def test_sizing_respects_available_cash(self):
        """Sizing must not commit more than cash minus the min-cash buffer."""
        self.engine._positions_manager.positions = []
        opps = [self._opp("A", 10.0), self._opp("B", 10.0)]

        with patch('trading_engine.data_provider') as dp, \
                patch('trading_engine.globalConfig') as cfg:
            # equity 1000 -> 10% per position = $100 -> 10 shares each.
            # cash 150 - 5% buffer (50) = $100 investable => only ONE position.
            dp.get_account_info.return_value = {
                'cash': 150.0, 'equity': 1000.0, 'buying_power': 1000.0}
            cfg.MAX_NEW_POSITIONS_PER_DAY = 5
            cfg.MAX_POSITIONS = 10
            cfg.POSITION_SIZE_PCT = 0.10
            cfg.MIN_CASH_PCT = 0.05
            cfg.STRATEGIES_ENABLED = ['rsi_mean_reversion']
            cfg.STRATEGY_ALLOCATION = {'rsi_mean_reversion': 1.0}

            allocs = self.engine.calculate_position_sizes(opps)

        total = sum(shares * op.entry_price for op, shares in allocs)
        self.assertLessEqual(total, 100.0 + 1e-6)
        self.assertEqual(len(allocs), 1)

    def test_sizing_returns_empty_when_no_investable_cash(self):
        with patch('trading_engine.data_provider') as dp, \
                patch('trading_engine.globalConfig') as cfg:
            dp.get_account_info.return_value = {
                'cash': 10.0, 'equity': 1000.0, 'buying_power': 1000.0}
            cfg.MAX_NEW_POSITIONS_PER_DAY = 5
            cfg.MAX_POSITIONS = 10
            cfg.POSITION_SIZE_PCT = 0.10
            cfg.MIN_CASH_PCT = 0.10  # buffer $100 > cash $10
            cfg.STRATEGIES_ENABLED = ['rsi_mean_reversion']
            cfg.STRATEGY_ALLOCATION = {'rsi_mean_reversion': 1.0}

            allocs = self.engine.calculate_position_sizes([self._opp()])

        self.assertEqual(allocs, [])

    # -- timestamps --------------------------------------------------------

    def test_session_summary_timestamp_is_utc(self):
        ts = self.engine.execute_trading_session([]).get('timestamp')
        self.assertIsNotNone(ts.tzinfo)
        self.assertEqual(ts.utcoffset(), timedelta(0))

    def test_record_order_timestamps_are_utc(self):
        summary = self._summary()
        self.engine._record_order(summary, symbol="AAPL", action="BUY")
        self.assertTrue(summary['orders'][0]['timestamp'].endswith("+00:00"))


if __name__ == '__main__':
    unittest.main()
