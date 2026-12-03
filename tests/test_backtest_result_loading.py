#!/usr/bin/env python3
"""Loading cached backtest results must tolerate NULL numeric columns.

The saver writes non-finite values (e.g. calmar_ratio with zero drawdown) as
NULL. The loader used ``float(d.get(key, 0))``, which still passes None when
the column exists, so one such row made every restart discard the morning's
cached run and redo the full 30-90 min backtest.
"""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'app'))

from storage.backend import dict_to_backtest_result  # noqa: E402

ROW = {
    "symbol": "BEN", "total_return": 0.12, "buy_and_hold_return": 0.08,
    "alpha": 0.04, "num_trades": 6, "win_rate": 1.0,
    "avg_trade_duration": 4.5, "max_drawdown": 0.0, "sharpe_ratio": 1.9,
    "calmar_ratio": None, "composite_score": None, "direction": "long",
    "profitable": True, "strategy_name": "rsi_mean_reversion",
    "params": '{"rsi_period": 8, "rsi_lower": 30, "rsi_upper": 60}',
}


class TestDictToBacktestResult(unittest.TestCase):
    def test_null_calmar_and_composite_load_as_zero(self):
        result = dict_to_backtest_result(dict(ROW))
        self.assertEqual(result.calmar_ratio, 0.0)
        self.assertEqual(result.composite_score, 0.0)
        self.assertEqual(result.sharpe_ratio, 1.9)
        self.assertEqual(result.params["rsi_period"], 8)

    def test_every_numeric_column_null_or_nan(self):
        row = dict(ROW)
        for key in ("total_return", "buy_and_hold_return", "alpha",
                    "num_trades", "win_rate", "avg_trade_duration",
                    "max_drawdown", "sharpe_ratio"):
            row[key] = None
        row["calmar_ratio"] = float("nan")
        result = dict_to_backtest_result(row)
        self.assertEqual(result.num_trades, 0)
        self.assertEqual(result.total_return, 0.0)
        self.assertFalse(math.isnan(result.calmar_ratio))

    def test_missing_columns_default(self):
        row = {k: v for k, v in ROW.items()
               if k not in ("calmar_ratio", "composite_score", "profitable")}
        result = dict_to_backtest_result(row)
        self.assertEqual(result.calmar_ratio, 0.0)
        self.assertFalse(result.profitable)


if __name__ == '__main__':
    unittest.main()
