"""No strategy in the library may see the future; allocation rules behave."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

from quant import allocation, policies, signals  # noqa: E402
from research import allocation_lab  # noqa: E402
from research.strategy_lab import ASSET_CLASSES, SECTORS  # noqa: E402
from research.strategy_library import etf_library, stock_library  # noqa: E402

CUT = 420
FACTORS = ["MTUM", "QUAL", "USMV", "VLUE"]


def panel(names, altered):
    """Random prices; ``altered`` changes everything after row CUT."""
    rng = np.random.default_rng(5)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, (520, len(names))), axis=0))
    if altered:
        close[CUT:] *= np.linspace(1.0, 2.0, 100)[:, None] * rng.uniform(0.5, 1.5, len(names))
    index = pd.bdate_range("2020-01-01", periods=520)
    close = pd.DataFrame(close, index=index, columns=names)
    open_ = close.shift(1).fillna(100.0)
    member = pd.DataFrame(True, index=index, columns=names)
    return {"open": open_, "close": close, "high": np.maximum(open_, close) * 1.004,
            "low": np.minimum(open_, close) * 0.996, "member": member}


def libraries(altered):
    stocks = panel(["SPY"] + [f"S{i}" for i in range(60)], altered)
    funds = panel(ASSET_CLASSES + SECTORS + FACTORS + ["BIL"], altered)
    return {**stock_library(stocks, 273), **etf_library(funds, 273, ASSET_CLASSES, SECTORS)}


def test_no_library_strategy_reacts_to_the_future():
    before, after = libraries(False), libraries(True)
    assert len(before) >= 38
    for name, spec in before.items():
        offset = list(spec["offsets"])[0]
        past = spec["build"](offset, None).iloc[:CUT]
        pd.testing.assert_frame_equal(past, after[name]["build"](offset, None).iloc[:CUT], obj=name)
        assert (past.fillna(0) > 0).any().any(), f"{name} never holds anything"
        assert past.sum(axis=1).max() <= 1.0 + 1e-5, name


def test_assets_a_rule_drops_are_sold():
    close = panel(["A", "B"], False)["close"]
    picks = iter(["A", "B"])
    table = policies.weight_targets(close, [300, 320], lambda _c: pd.Series({next(picks): 1.0}))
    assert table.iloc[300].tolist() == [1.0, 0.0] and table.iloc[320].tolist() == [0.0, 1.0]


def test_periodic_fund_rules_state_a_weight_for_every_asset():
    funds = panel(ASSET_CLASSES + SECTORS + FACTORS + ["BIL"], False)
    for name, spec in etf_library(funds, 273, ASSET_CLASSES, SECTORS).items():
        decided = spec["build"](0, None).dropna(how="all").iloc[1:]
        np.testing.assert_allclose(decided.sum(axis=1), 1.0, atol=1e-5, err_msg=name)


def test_trend_quality_matches_a_direct_regression():
    close = panel(["A"], False)["close"]
    y = np.log(close["A"].iloc[-90:].to_numpy())
    slope, intercept = np.polyfit(np.arange(90), y, 1)
    fit = 1 - np.var(y - slope * np.arange(90) - intercept) / np.var(y)
    assert signals.trend_quality(close).iloc[-1, 0] == pytest.approx((np.exp(slope * 252) - 1) * fit)


def test_rolling_beta_matches_covariance_ratio():
    close = panel(["A", "M"], False)["close"]
    r = close.pct_change().iloc[-252:]
    assert signals.rolling_beta(close, close["M"]).iloc[-1]["A"] == pytest.approx(
        r["A"].cov(r["M"]) / r["M"].var())


def test_minimum_variance_prefers_the_calm_asset():
    rng = np.random.default_rng(0)
    r = pd.DataFrame(rng.normal(0, [0.01, 0.02], (500, 2)), columns=["calm", "wild"])
    w = policies.min_variance_weights(r)
    assert w.sum() == pytest.approx(1) and w["calm"] == pytest.approx(0.8, abs=0.04)


def test_turn_of_month_covers_last_and_first_three_sessions():
    index = pd.bdate_range("2024-04-01", "2024-05-31")
    held = policies.turn_of_month(index).shift(1)  # held on the session after the decision
    days = [str(d.date()) for d in index[held.fillna(False).astype(bool)]]
    assert days == ["2024-04-02", "2024-04-03", "2024-04-30", "2024-05-01",
                    "2024-05-02", "2024-05-03", "2024-05-31"]


# -- allocation ------------------------------------------------------------

BASE = pd.Series({"good": 0.6, "bad": 0.3})


def history(days=300):
    rng = np.random.default_rng(1)
    return pd.DataFrame({"good": rng.normal(0.001, 0.005, days), "bad": rng.normal(-0.002, 0.02, days)},
                        index=pd.bdate_range("2023-01-02", periods=days))


@pytest.mark.parametrize("name", allocation.RULES)
def test_rules_never_lever_and_fall_back_without_history(name):
    weights = allocation.RULES[name](BASE, history())
    assert (weights >= 0).all() and weights.sum() <= BASE.sum() + 1e-9
    pd.testing.assert_series_equal(allocation.RULES[name](BASE, history(20)), BASE)


def test_rules_favour_the_better_strategy():
    for name in ("inverse_vol_63", "sharpe_tilt_252", "winners_126", "drawdown_cut_10", "equity_trend_200"):
        weights = allocation.RULES[name](BASE, history())
        assert weights["good"] / weights.sum() > 2 / 3, name


def test_turnover_limit():
    new, old = pd.Series({"a": 1.0, "b": 0.0}), pd.Series({"a": 0.0, "b": 1.0})
    assert allocation.limit_turnover(new, old, 0.2).tolist() == pytest.approx([0.2, 0.8])
    assert allocation.limit_turnover(new, old, 1.0).tolist() == pytest.approx([1.0, 0.0])


def test_book_returns_by_hand():
    r = np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.0]])
    out, _ = allocation_lab.book_returns(r, np.zeros(3), np.array([0]), np.array([[0.5, 0.5]]), 5.0)
    assert out.tolist() == pytest.approx([0.05, 0.0])
    moved, _ = allocation_lab.book_returns(
        r, np.zeros(3), np.array([0, 1]), np.array([[0.5, 0.5], [0.0, 1.0]]), 100.0)
    # After the gain 55/105 sits in the first strategy; all of it moves: 2 sides at 1%.
    assert moved[1] == pytest.approx(-2 * (0.55 / 1.05) * 0.01)


def test_weight_path_ignores_later_returns():
    r = history()
    days = allocation_lab.week_ends(r.index, 100)
    altered = r.copy()
    altered.iloc[days[10] + 1:] *= -5
    rule = allocation.RULES["sharpe_tilt_252"]
    a = allocation_lab.weight_path(r, BASE, rule, days, 0.2)
    b = allocation_lab.weight_path(altered, BASE, rule, days, 0.2)
    np.testing.assert_allclose(a[:11], b[:11])
    assert not np.allclose(a[-1], b[-1])
