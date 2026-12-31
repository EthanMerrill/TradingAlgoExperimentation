"""Live ETF rotation: schedule, plan contents and parity with the lab rule."""
import os
import sys
from datetime import date, datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

from quant import policies  # noqa: E402
from strategies import etf_rotation as mod  # noqa: E402
from strategies.base import StrategyContext  # noqa: E402

HOLIDAYS = {date(2027, 1, 1)}
DECISION = date(2026, 12, 31)


@pytest.fixture(autouse=True)
def calendar(monkeypatch):
    def session(day):
        return None if day.weekday() >= 5 or day in HOLIDAYS else ("09:30", "16:00")
    monkeypatch.setattr(mod, "get_session", session)


@pytest.fixture
def closes(monkeypatch):
    names = sorted(mod.TREND_ASSETS)
    index = pd.bdate_range(end=pd.Timestamp(DECISION), periods=300)
    drift = np.linspace(-0.001, 0.0015, len(names))
    steps = np.random.default_rng(0).normal(drift, 0.008, (300, len(names)))
    table = pd.DataFrame(100 * np.exp(steps.cumsum(axis=0)), index=index, columns=names)
    monkeypatch.setattr(mod, "fetch_daily_closes", lambda *a, **k: table.copy())
    return table


def plan(positions=(), as_of=datetime(2027, 1, 4, 9, 36)):
    held = [SimpleNamespace(symbol=s, strategy_name=n, closed=False) for s, n in positions]
    return mod.ETFRotationStrategy().rebalance_plan(StrategyContext(
        positions_manager=SimpleNamespace(positions=held), as_of=as_of))


def test_due_on_first_three_sessions_of_the_month_only():
    due = [d for d in range(1, 32)
           if mod.ETFRotationStrategy().is_rebalance_due(datetime(2027, 1, d, 10, 0))]
    assert due == [4, 5, 6]


def test_weights_match_the_tested_rule_and_fill_the_budget(closes):
    weights = {e.symbol: e.extra["weight"] for e in plan().entries}
    rule = policies.rotation_weights(closes.tail(253), mod.TREND_ASSETS, mod.MOMENTUM_ASSETS)
    for source, weight in rule[rule > 0].items():
        assert weights[mod.TRADED_FUND[source]] == pytest.approx(weight)
    assert sum(weights.values()) == pytest.approx(1.0)


def test_catch_up_day_repeats_the_same_plan(closes):
    first, later = plan(), plan(as_of=datetime(2027, 1, 6, 9, 36))
    assert [(e.symbol, e.extra) for e in first.entries] == [(e.symbol, e.extra) for e in later.entries]
    assert later.notes["decision_close"] == str(DECISION)


def test_holdings_are_kept_resized_or_sold_and_other_strategies_ignored(closes):
    wanted = plan().entries[0].symbol
    unwanted = next(t for t in mod.TRADED_FUND.values()
                    if t not in {e.symbol for e in plan().entries})
    result = plan([(wanted, "etf_rotation"), (unwanted, "etf_rotation"), ("AAPL", "momentum_rank")])
    assert result.exits == [(unwanted, "rotation_exit")]
    assert set(result.targets) == {wanted}
    assert wanted not in {e.symbol for e in result.entries}


@pytest.mark.parametrize("damage", [
    lambda t: t.drop(columns="GLD"), lambda t: t.iloc[:-1], lambda t: t.tail(100),
    lambda t: t.assign(SPY=t["SPY"].where(t.index < t.index[-1]))])
def test_incomplete_data_means_no_plan(closes, monkeypatch, damage):
    monkeypatch.setattr(mod, "fetch_daily_closes", lambda *a, **k: damage(closes))
    assert plan([("GLDM", "etf_rotation")]) is None


def test_every_signal_asset_has_a_distinct_traded_fund():
    assert set(mod.TREND_ASSETS) | set(mod.MOMENTUM_ASSETS) | {mod.CASH_ASSET} == set(mod.TRADED_FUND)
    assert len(set(mod.TRADED_FUND.values())) == len(mod.TRADED_FUND)


def test_cycle_without_per_symbol_strategies_skips_backtests(monkeypatch):
    import asyncio
    import main
    monkeypatch.setattr(main.globalConfig, "STRATEGIES_ENABLED", ["etf_rotation", "momentum_rank"])
    monkeypatch.setattr(main.data_provider, "get_stock_universe",
                        lambda: pytest.fail("the universe scan is not needed"))
    algorithm = main.TradingAlgorithm.__new__(main.TradingAlgorithm)
    assert asyncio.run(algorithm._get_backtest_results(force_backtest=True)) == []
