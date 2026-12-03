#!/usr/bin/env python3
"""Order-ledger statuses for entries, and placeholder fields for
portfolio-strategy (momentum_rank) positions.

* Entries were always written to the ledger as 'new' (REXR still read 'new'
  after it filled), and entries cancelled unfilled left no ledger row at all.
* momentum_rank positions carry no SL/TP and no RSI params, but the broker
  join invented SL/TP at the default percentages and the API showed RSI
  14/0/0 and alpha 0 as if they were the trade's settings.
"""
import os
import sys
import unittest
from unittest.mock import Mock, patch

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'app'))

from health_server import _blank_placeholder_params  # noqa: E402
from positions import PositionsManager  # noqa: E402
from trading_engine import TradingEngine, TradingOpportunity  # noqa: E402


def _opportunity(symbol="AAPL", entry_price=100.0) -> TradingOpportunity:
    return TradingOpportunity(
        symbol=symbol, current_rsi=25.0, target_rsi_lower=30,
        target_rsi_upper=70, rsi_period=14, backtest_return=0.15, alpha=0.05,
        win_rate=0.9, entry_price=entry_price,
        stop_loss_price=entry_price * 0.95,
        take_profit_price=entry_price * 1.10, num_trades=10)


class TestEntryLedgerStatus(unittest.TestCase):
    def setUp(self):
        with patch('trading_engine.data_provider'):
            self.engine = TradingEngine()
        self.engine._positions_manager = Mock()
        self.engine._positions_manager.positions = []
        self.engine.ENTRY_FILL_WAIT_SECONDS = 0
        self.engine.dry_run = False
        self.engine.trading_client = Mock()
        self.engine.trading_client.submit_order.return_value = Mock(id="o1")

    def _place(self, wait_result, requery=(None, None), settled=True):
        with patch('trading_engine.is_regular_trading_hours',
                   return_value=True), \
                patch.object(self.engine, '_make_unique_client_order_id',
                             return_value="AAPL-BUY-TEST"), \
                patch.object(self.engine, '_wait_for_entry_fill',
                             return_value=wait_result), \
                patch.object(self.engine, '_cancel_entry_order'), \
                patch.object(self.engine, '_wait_for_orders_cancelled',
                             return_value=settled), \
                patch.object(self.engine, '_requery_entry_fill',
                             return_value=requery), \
                patch.object(self.engine, 'place_oco_close_order',
                             return_value=True), \
                patch('trading_engine.storage.save_orders') as save:
            ok = self.engine.place_buy_order(_opportunity(), 5)
        orders = [o for call in save.call_args_list for o in call[0][0]]
        return ok, orders

    def test_confirmed_fill_recorded_as_filled(self):
        ok, orders = self._place((100.0, 5.0, 'filled'))
        self.assertTrue(ok)
        self.assertEqual(len(orders), 1)
        self.assertEqual(orders[0].status, 'filled')
        self.assertIsNotNone(orders[0].filled_at)

    def test_partial_fill_before_cancel_recorded_with_filled_qty(self):
        ok, orders = self._place((None, None, 'partially_filled'),
                                 requery=(100.0, 2.0))
        self.assertTrue(ok)
        self.assertEqual(orders[0].status, 'canceled')
        self.assertEqual(orders[0].qty, 2.0)

    def test_unfilled_entry_is_recorded_as_canceled(self):
        ok, orders = self._place((None, None, 'new'), requery=(None, None))
        self.assertFalse(ok)
        self.assertEqual(len(orders), 1)
        self.assertEqual(orders[0].status, 'canceled')
        self.assertEqual(orders[0].qty, 5.0)
        self.assertIsNone(orders[0].filled_at)

    def test_rejected_entry_is_recorded_with_broker_status(self):
        ok, orders = self._place((None, None, 'rejected'))
        self.assertFalse(ok)
        self.assertEqual(orders[0].status, 'rejected')


class TestPortfolioPositionFields(unittest.TestCase):
    BROKER_ROW = pd.Series({"symbol": "BEN", "qty": 9.0,
                            "avg_entry_price": 34.5, "current_price": 34.2})

    def test_portfolio_position_has_no_sl_tp(self):
        meta = {"strategy_name": "momentum_rank",
                "stop_loss_price": 32.775, "take_profit_price": 39.675}
        pos = PositionsManager._position_from_broker(self.BROKER_ROW, meta)
        self.assertIsNone(pos.stop_loss_price)
        self.assertIsNone(pos.take_profit_price)

    def test_rsi_position_keeps_default_sl_tp(self):
        meta = {"strategy_name": "rsi_mean_reversion"}
        pos = PositionsManager._position_from_broker(self.BROKER_ROW, meta)
        self.assertIsNotNone(pos.stop_loss_price)
        self.assertIsNotNone(pos.take_profit_price)

    def test_api_blanks_portfolio_placeholders_only(self):
        rows = [
            {"symbol": "BEN", "strategy_name": "momentum_rank",
             "rsi_period": 14, "rsi_lower": 0, "rsi_upper": 0,
             "current_rsi": 0.0, "alpha": 0.0,
             "stop_loss_price": 32.77, "take_profit_price": 39.67},
            {"symbol": "REXR", "strategy_name": "rsi_mean_reversion",
             "rsi_period": 8, "rsi_lower": 40, "rsi_upper": 60,
             "current_rsi": 35.8, "alpha": 0.02,
             "stop_loss_price": 34.5, "take_profit_price": 41.77},
        ]
        _blank_placeholder_params(rows)
        for key in ("rsi_period", "rsi_lower", "rsi_upper", "current_rsi",
                    "alpha", "stop_loss_price", "take_profit_price"):
            self.assertIsNone(rows[0][key], key)
        self.assertEqual(rows[1]["rsi_period"], 8)
        self.assertEqual(rows[1]["stop_loss_price"], 34.5)


if __name__ == '__main__':
    unittest.main()
