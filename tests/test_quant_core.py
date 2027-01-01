"""Hand-checkable tests of the research-to-live quant core."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

from evaluation.metrics import sharpe  # noqa: E402
from quant import policies, signals  # noqa: E402
from quant.simulator import simulate  # noqa: E402
from research.strategy_lab import describe, null_comparison  # noqa: E402


def table(rows, cols=("A", "B"), start="2024-01-01"):
    return pd.DataFrame(rows, columns=list(cols), dtype=float,
                        index=pd.bdate_range(start, periods=len(rows)))


def random_prices(n=400, m=6, seed=0):
    rng = np.random.default_rng(seed)
    path = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, (n, m)), axis=0))
    return pd.DataFrame(path, index=pd.bdate_range("2020-01-01", periods=n),
                        columns=[f"S{j}" for j in range(m)])


class TestSimulator:
    def test_decision_trades_at_next_open_not_same_close(self):
        close = table([[10, 1], [20, 1], [22, 1]])
        open_ = table([[10, 1], [20, 1], [21, 1]])
        targets = table([[1.0, np.nan], [np.nan] * 2, [np.nan] * 2])
        r = simulate(targets, open_, close, cost_bps=0, cash0=100)
        # The jump from 10 to 20 happens before the fill at 20: not earned.
        assert r.equity.tolist() == pytest.approx([100, 100, 110])

    def test_costs_charged_on_both_sides(self):
        flat = table([[10, 1]] * 4)
        targets = table([[0.5, np.nan], [0.0, np.nan], [np.nan] * 2, [np.nan] * 2])
        r = simulate(targets, flat, flat, cost_bps=100, cash0=100)
        assert r.equity.iloc[-1] == pytest.approx(99.0)
        assert len(r.trades) == 1 and r.trades[0]["return"] < 0

    def test_never_levers_up(self):
        flat = table([[10, 10]] * 3)
        targets = table([[1.0, 1.0], [np.nan] * 2, [np.nan] * 2])
        r = simulate(targets, flat, flat, cost_bps=5, cash0=100)
        assert r.exposure <= 1.0 and r.equity.min() > 99

    def test_delisted_name_is_sold_at_last_close(self):
        close = table([[10, 1], [10, 1], [4, 1], [np.nan, 1], [np.nan, 1]])
        targets = table([[1.0, np.nan]] + [[np.nan] * 2] * 4)
        r = simulate(targets, close, close, cost_bps=0, cash0=100)
        assert r.equity.iloc[-1] == pytest.approx(40)
        assert r.trades[0]["return"] == pytest.approx(-0.6)

    def test_band_skips_small_resizes(self):
        close = table([[10, 1], [10, 1], [10.5, 1], [10.5, 1]])
        targets = table([[0.5, np.nan], [np.nan] * 2, [0.5, np.nan], [np.nan] * 2])
        kept = simulate(targets, close, close, cost_bps=0, band=0.2)
        resized = simulate(targets, close, close, cost_bps=0, band=0.0)
        assert kept.turnover < resized.turnover


class TestNoLookahead:
    """Changing the future must not change any past signal or target."""

    @pytest.mark.parametrize("fn", [
        signals.momentum, signals.risk_adjusted_momentum, signals.realized_vol,
        signals.rsi, lambda c: signals.sma(c, 50),
        lambda c: policies.weight_targets(c, range(252, 399, 5), policies.trend_weights),
        lambda c: policies.rank_targets(
            signals.momentum(c), c.notna(), range(0, 399, 5), policies.RankRule(2, 3)),
    ])
    def test_past_is_unchanged(self, fn):
        close = random_prices()
        altered = close.copy()
        altered.iloc[350:] *= np.linspace(1, 3, 50)[:, None] * np.arange(1, 7)
        pd.testing.assert_frame_equal(fn(close).iloc[:350], fn(altered).iloc[:350])


class TestPolicies:
    def test_buffer_keeps_holding_until_it_leaves_the_zone(self):
        scores = pd.Series({"A": 5, "B": 4, "C": 3, "D": 2, "E": 1}, dtype=float)
        assert policies.rank_buffer_selection(scores, ["C"], 2, 3) == ["C", "A"]
        assert policies.rank_buffer_selection(scores, ["D"], 2, 3) == ["A", "B"]

    def test_trend_weights_hold_only_uptrends_within_caps(self):
        up, down = np.linspace(100, 200, 300), np.linspace(200, 100, 300)
        noise = np.random.default_rng(0).normal(0, 0.3, (300, 2))
        close = table(np.column_stack([up, down]) + noise, start="2022-01-03")
        w = policies.trend_weights(close, max_weight=0.4)
        assert w["B"] == 0 and 0 < w["A"] <= 0.4

    def test_dual_momentum_leaves_slots_empty_when_assets_fall(self):
        t = np.arange(300.0)
        close = table(np.column_stack([100 + t, 500 - t, 100 + 2 * t]), cols="ABC")
        w = policies.dual_momentum_weights(close, top=3)
        assert w["B"] == 0 and w["A"] == w["C"] == pytest.approx(1 / 3)
        assert policies.park_cash(w, "BIL")["BIL"] == pytest.approx(1 / 3)

    def test_rotation_is_the_average_of_its_two_rules(self):
        close = random_prices()
        names = list(close.columns)
        w = policies.rotation_weights(close, names, names[:4])
        expected = 0.5 * policies.trend_weights(close) + 0.5 * policies.dual_momentum_weights(
            close[names[:4]]).reindex(names, fill_value=0)
        pd.testing.assert_series_equal(w, expected, check_names=False)
        assert w.sum() <= 1 + 1e-9

    def test_vol_target_only_reduces(self):
        close = random_prices(seed=3)
        base = policies.trend_weights(close, max_weight=1.0)
        cut = policies.trend_weights(close, max_weight=1.0, vol_target=0.02)
        assert cut.sum() < base.sum()
        assert policies.trend_weights(close, max_weight=1.0, vol_target=9.0).equals(base)

    def test_slot_targets_respect_slots_and_max_hold(self):
        score = table([[1, 2]] * 6)
        never = score.isna()
        t = policies.slot_targets(score, never, slots=1, max_hold=2)
        assert t.iloc[0]["B"] == 1.0 and np.isnan(t.iloc[0]["A"])
        assert t.iloc[2]["B"] == 0.0 and t.iloc[2]["A"] == 1.0

    def test_rsi_bounds_and_flat_series(self):
        close = random_prices()
        r = signals.rsi(close, 2).dropna()
        assert r.min().min() >= 0 and r.max().max() <= 100
        flat = signals.rsi(table([[5, 5]] * 10), 2)
        assert (flat.iloc[3:] == 50).all().all()

    def test_rebalance_days_are_period_ends_and_exclude_unfinished_period(self):
        idx = pd.bdate_range("2024-01-01", "2024-03-15")
        days = idx[policies.rebalance_days(idx, "M")]
        assert [str(d.date()) for d in days] == ["2024-01-31", "2024-02-29"]


class TestLabStatistics:
    INDEX = pd.bdate_range("2020-01-01", periods=1000)

    def noise(self, seed):
        r = np.random.default_rng(seed).normal(0, 0.01, 1000)
        return pd.Series(r - r.mean() + 0.0005, index=self.INDEX)

    def test_rule_no_better_than_shuffled_scores_is_not_flattered(self):
        """Every book has the same edge; averaging five must not look like skill."""
        books = [self.noise(s) for s in range(5)]
        null = [self.noise(s) for s in range(10, 60)]
        assert (sharpe(pd.concat(books, axis=1).mean(axis=1))
                > max(sharpe(x) for x in null))
        assert 5 < null_comparison(books, null, slice(None))["pct"] < 95

    def test_first_day_loss_counts_as_drawdown(self):
        r = self.noise(1)
        r.iloc[0] = -0.5
        assert describe(r, self.noise(2), r * 0)["max_dd"] >= 0.5
