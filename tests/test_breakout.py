"""Hand-checkable tests of the Turtle simulator."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

from quant.breakout import (  # noqa: E402
    TurtleRule, _bars, average_true_range, previous_breakout_won, simulate_turtle)

FAST = TurtleRule(entry_days=5, exit_days=3, risk=0.01, max_units=1)


def bars(closes, spread=1.0, **override):
    """One market; each bar opens at the previous close."""
    close = np.asarray(closes, dtype=float)
    open_ = np.append(close[0], close[:-1])
    table = {"open": open_, "close": close, "high": np.maximum(open_, close) + spread / 2,
             "low": np.minimum(open_, close) - spread / 2}
    for field, changes in override.items():
        for row, value in changes.items():
            table[field][row] = value
    index = pd.bdate_range("2024-01-01", periods=len(close))
    return {k: pd.DataFrame({"A": v}, index=index) for k, v in table.items()}


FLAT = [100.0] * 25


def test_n_of_a_flat_market_is_its_daily_range():
    p = bars(FLAT)
    assert average_true_range(p["high"], p["low"], p["close"]).iloc[-1, 0] == pytest.approx(1.0)


def test_breakout_fills_at_the_level_and_risks_the_unit():
    p = bars(FLAT + [102.0])
    r = simulate_turtle(p, FAST, cost_bps=0)
    # N = 1, so 1% of equity per N is 100% of equity: capped at no leverage.
    # Filled at the 5-day high of 100.5, closed at 102.
    assert r.equity.iloc[-1] == pytest.approx(102 / 100.5)


def test_gap_through_the_level_fills_at_the_open():
    p = bars(FLAT + [106.0], open={25: 105.0}, low={25: 104.9})
    assert simulate_turtle(p, FAST, cost_bps=0).equity.iloc[-1] == pytest.approx(106 / 105)


def test_stop_is_two_n_below_the_fill_and_gaps_hurt():
    small = TurtleRule(entry_days=5, exit_days=40, risk=0.001, max_units=1)
    p = bars(FLAT + [101.0, 99.0])  # stop at 98.5 = 100.5 - 2 x 1.0, low is 98.5
    trade = simulate_turtle(p, small, cost_bps=0).trades[0]
    assert trade["return"] == pytest.approx(98.5 / 100.5 - 1)
    gapped = bars(FLAT + [101.0, 95.0], open={26: 96.0}, high={26: 96.5})
    assert simulate_turtle(gapped, small, cost_bps=0).trades[0]["return"] == pytest.approx(96 / 100.5 - 1)


def test_pyramid_adds_every_half_n_up_to_the_limit():
    rule = TurtleRule(entry_days=5, exit_days=3, risk=0.001, max_units=4)
    p = bars(FLAT + [104.0, 104.0, 90.0])  # all four units fill on the breakout day
    trade = simulate_turtle(p, rule, cost_bps=0).trades[0]
    assert trade["units"] == 4
    # Fills 100.5, 101, 101.5, 102; the 3-day low of 99.5 is under the stop at 100.
    average = np.average([100.5, 101, 101.5, 102], weights=[1, 1, 1, 1])
    assert trade["return"] == pytest.approx(100 / average - 1, abs=1e-3)


def test_shorts_mirror_longs():
    rule = TurtleRule(entry_days=5, exit_days=3, risk=0.001, max_units=1, allow_short=True)
    r = simulate_turtle(bars(FLAT + [98.0, 96.0]), rule, cost_bps=0, short_fee=0)
    assert r.equity.iloc[-1] == pytest.approx(1 + 0.001 * (99.5 - 96))
    assert simulate_turtle(bars(FLAT + [98.0, 96.0]), FAST, cost_bps=0).exposure == 0


def test_system_one_skips_after_a_winner_only():
    winner = FLAT + [103, 108, 113, 118, 110, 100] + [100] * 8
    lost = previous_breakout_won(_bars(bars(FLAT + [101, 97] + FLAT), FAST), 2.0)
    won = previous_breakout_won(_bars(bars(winner), FAST), 2.0)
    assert won[-1, 0] and not won[25, 0]
    assert not lost[28, 0]


def test_never_levered_unless_allowed_and_future_does_not_leak():
    rng = np.random.default_rng(3)
    index = pd.bdate_range("2020-01-01", periods=500)
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, (500, 5)), axis=0)),
                         index=index, columns=list("ABCDE"))
    open_ = close.shift(1).fillna(100.0)
    panel = {"open": open_, "close": close, "high": np.maximum(open_, close) * 1.005,
             "low": np.minimum(open_, close) * 0.995}
    rule = TurtleRule(20, 10, skip_after_winner=True, allow_short=True)
    full = simulate_turtle(panel, rule)
    cut = simulate_turtle({k: v.iloc[:300] for k, v in panel.items()}, rule)
    pd.testing.assert_series_equal(full.equity.iloc[:300], cut.equity, check_freq=False)
    assert 0 < full.exposure <= 1.02
