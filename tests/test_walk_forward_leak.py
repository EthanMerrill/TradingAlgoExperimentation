"""Out-of-sample results must contain out-of-sample trades only."""
import os
import sys
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

from strategies.rsi import RSIStrategy  # noqa: E402
from walk_forward import WalkForwardValidator, WalkForwardWindow  # noqa: E402


def bars(n=260, seed=1):
    close = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.02, n)))
    index = pd.bdate_range("2024-01-01", periods=n)
    return pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99,
                         "close": close, "volume": 1e6}, index=index)


PARAMS = {"rsi_period": 2, "rsi_lower": 30, "rsi_upper": 60, "direction": "long"}


def test_no_trade_is_entered_before_the_out_of_sample_window():
    data, start = bars(), datetime(2024, 8, 1)
    validator = WalkForwardValidator(SimpleNamespace(strategy=RSIStrategy.create()))
    result = validator._run_oos_backtest(
        "X", start, datetime(2024, 11, 1), SimpleNamespace(params=dict(PARAMS)), "long", data)
    assert result.num_trades > 3
    assert min(t["entry_date"] for t in result.trade_details) >= start
    assert "trade_start" not in result.params


def test_benchmark_starts_with_the_window():
    data, start = bars(), pd.Timestamp("2024-08-01")
    result = RSIStrategy.create().backtest(data, "X", trade_start=start, **PARAMS)
    window = data.loc[start:, "close"]
    assert np.isclose(result.buy_and_hold_return, window.iloc[-1] / window.iloc[0] - 1)


def test_unvalidated_symbol_never_reports_in_sample_results():
    window = WalkForwardWindow(
        1, datetime(2024, 1, 1), datetime(2024, 6, 1), datetime(2024, 6, 1), datetime(2024, 8, 1),
        2, 30, 60, is_total_return=0.5, is_sharpe_ratio=2.0, is_num_trades=9,
        is_optimized=True, best_params=dict(PARAMS))
    out = WalkForwardValidator(SimpleNamespace(strategy=None))._aggregate_windows("X", "long", [window])
    assert not out.profitable and out.alpha == 0 and out.oos_total_return == 0


def test_data_ending_before_the_window_gives_no_trade():
    """A name delisted before the window must not trade on its last bar."""
    strategy, data = RSIStrategy.create(), bars()
    entries = [t["entry_date"] for t in strategy.backtest(
        data, "X", close_open_at_end=True, **PARAMS).trade_details]
    data = data.loc[:entries[5]]                      # an entry on the last bar
    result = strategy.backtest(data, "X", trade_start=datetime(2030, 1, 1),
                               close_open_at_end=True, **PARAMS)
    assert result.num_trades == 0 and result.total_return == 0


def test_loss_on_the_first_day_of_the_window_counts_as_drawdown():
    strategy, data = RSIStrategy.create(), bars()
    entry = strategy.backtest(data, "X", **PARAMS).trade_details[5]["entry_date"]
    data = data.loc[:entry].copy()
    data.loc[entry, ["low", "close"]] = data.loc[entry, "open"] * 0.8
    result = strategy.backtest(data, "X", trade_start=entry, **PARAMS)
    assert result.total_return < -0.04
    assert np.isclose(abs(result.max_drawdown), -result.total_return)
