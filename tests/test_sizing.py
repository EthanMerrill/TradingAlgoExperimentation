"""Position sizing (execution/sizing.py) and its use by the engine."""
import math
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

from execution.sizing import (Candidate, SizingPolicy, allocate_entries,
                              annualized_volatility, position_notional,
                              strategy_budgets)
from trading_engine import TradingEngine, TradingOpportunity

BASE = SizingPolicy(size_pct=0.1)


# -- budgets -----------------------------------------------------------------

@pytest.mark.parametrize("alloc,expected", [
    ({}, {"a": 500, "b": 500}),
    ({"a": 0.8, "b": 0.2}, {"a": 800, "b": 200}),
    ({"a": 0.75}, {"a": 750, "b": 250}),
    ({"a": 0.85, "b": 0.1}, {"a": 850, "b": 100}),       # may leave cash idle
    ({"a": 1.0, "b": 1.0}, {"a": 500, "b": 500}),        # over-allocated
    ({"a": 0.75, "b": 0.0}, {"a": 750, "b": 0}),         # 0 = no capital
    ({"a": 0, "b": 0}, {"a": 0, "b": 0}),                # not an even split
    ({"a": None, "b": 0.4}, {"a": 600, "b": 400}),
])
def test_strategy_budgets(alloc, expected):
    assert strategy_budgets(1000, ["a", "b"], alloc) == pytest.approx(expected)


# -- one position ------------------------------------------------------------

def test_equal_weight_by_default():
    assert position_notional(1000, BASE, price=50, stop_price=49,
                             annual_vol=2.0) == 100


def test_risk_per_trade_limits_wide_stops_only():
    policy = SizingPolicy(size_pct=0.1, risk_per_trade_pct=0.005)
    assert position_notional(1000, policy, price=100, stop_price=90) \
        == pytest.approx(50)                              # 0.5% / 10%
    assert position_notional(1000, policy, price=100, stop_price=110) \
        == pytest.approx(50)                              # short: stop above
    assert position_notional(1000, policy, price=100, stop_price=98) == 100
    assert position_notional(1000, policy, price=100) == 100


def test_vol_target_cap_and_exposure():
    policy = SizingPolicy(size_pct=0.1, vol_target_pct=0.02, exposure=0.5)
    assert position_notional(1000, policy, price=1, annual_vol=0.4) \
        == pytest.approx(25)
    assert position_notional(1000, policy, price=1, annual_vol=None) == 50


def test_annualized_volatility():
    prices = 100 * np.exp(np.cumsum([0.01, -0.01] * 15))
    assert annualized_volatility(prices) == pytest.approx(
        0.01 * math.sqrt(20 / 19) * math.sqrt(252))
    assert annualized_volatility(prices[:10]) is None
    assert annualized_volatility([100.0] * 30) is None
    assert annualized_volatility([float("nan")] * 30) is None


# -- allocation --------------------------------------------------------------

def cand(name, price=10.0, strategy="s"):
    return Candidate(item=name, symbol=name, strategy=strategy, price=price)


def allocate(cands, **kw):
    args = dict(equity=1000, capital=1000, max_new=2, budgets={"s": 1000},
                used={})
    return allocate_entries(cands, BASE, **{**args, **kw})


def test_unusable_candidates_do_not_consume_slots():
    cands = [cand("BROKE", strategy="spent"), cand("PRICEY", price=500),
             cand("ZERO", price=0.0), cand("NAN", price=float("nan")),
             cand("A"), cand("B"), cand("C")]
    assert allocate(cands, budgets={"s": 1000, "spent": 0}) == [
        ("A", 10), ("B", 10)]


def test_budget_capital_and_position_caps():
    assert allocate([cand("A"), cand("B")], budgets={"s": 150}) == [
        ("A", 10), ("B", 5)]
    assert allocate([cand("A"), cand("B")], capital=130) == [("A", 10), ("B", 3)]
    assert allocate([cand("A")], per_position_cap=40) == [("A", 4)]
    assert allocate([cand("A")], used={"s": 970}) == [("A", 3)]


def test_no_slots_or_capital():
    assert allocate([cand("A")], max_new=0) == []
    assert allocate([cand("A")], capital=0) == []


# -- engine ------------------------------------------------------------------

@pytest.fixture(name="engine")
def _engine():
    cfg = SimpleNamespace(
        MAX_NEW_POSITIONS_PER_DAY=2, MAX_POSITIONS=10, POSITION_SIZE_PCT=0.1,
        MIN_CASH_PCT=0.0, MAX_SHORT_LONG_RATIO=0.3,
        STRATEGIES_ENABLED=["a", "b"], STRATEGY_ALLOCATION={"a": 1.0, "b": 0.0})
    with patch("trading_engine.data_provider") as dp, \
            patch("trading_engine.globalConfig", cfg):
        dp.get_account_info.return_value = {
            "cash": 100_000.0, "equity": 100_000.0, "buying_power": 100_000.0}
        engine = TradingEngine()
        engine._positions_manager = Mock(positions=[])
        engine.cfg = cfg
        yield engine


def opp(symbol, strategy="a", price=100.0, stop=95.0):
    return TradingOpportunity(
        symbol=symbol, backtest_return=0, alpha=0, win_rate=0,
        entry_price=price, stop_loss_price=stop, take_profit_price=None,
        strategy_name=strategy)


def sizes(allocations):
    return {o.symbol: n for o, n in allocations}


def test_engine_skipped_opportunity_does_not_block_the_next(engine):
    opps = [opp("X", "b"), opp("Y", "b"), opp("GOOD"), opp("ZERO", price=0.0)]
    assert sizes(engine.calculate_position_sizes(opps)) == {"GOOD": 100}
    assert sizes(engine.calculate_short_position_sizes(opps)) == {"GOOD": 100}


def test_engine_scales_by_exposure_multiplier(engine):
    engine._risk_guard = Mock(exposure_multiplier=Mock(return_value=0.25))
    assert sizes(engine.calculate_position_sizes([opp("A")])) == {"A": 25}
    assert sizes(engine.calculate_short_position_sizes([opp("A")])) == {"A": 25}


def test_engine_optional_risk_and_vol_sizing(engine):
    engine.cfg.RISK_PER_TRADE_PCT = 0.0025
    assert sizes(engine.calculate_position_sizes([opp("A")])) == {"A": 50}
    engine.cfg.POSITION_VOL_TARGET_PCT = 0.01
    closes = pd.DataFrame({"close": 100 * np.exp(
        np.cumsum([0.05, -0.05] * 15))})
    with patch.object(engine, "_fetch_ohlcv_once", return_value=closes):
        assert sizes(engine.calculate_position_sizes([opp("A")])) == {"A": 12}
