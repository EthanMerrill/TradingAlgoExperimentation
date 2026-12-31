"""ETF rotation from signal to fills on a small account, over two months."""
import pandas as pd
import pytest

from strategies.etf_rotation import ETFRotationStrategy, TRADED_FUND
from strategies.base import LiveSignal, RebalancePlan
from test_rebalance_execution import _env  # noqa: F401  pylint: disable=unused-import

NAME = "etf_rotation"
PRICES = {"SPYM": 86.0, "QQQM": 260.0, "SCHF": 26.0, "GLDM": 88.0, "BIL": 91.5, "SCHE": 33.0}


def rotation(weights, held=()):
    weights = pd.Series(weights)
    return RebalancePlan(
        strategy_name=NAME, slots=len(weights), min_cash_pct=0.0,
        exits=[(s, "rotation_exit") for s in held if s not in weights],
        entries=[LiveSignal(symbol=s, strategy_name=NAME, extra={"weight": w})
                 for s, w in weights.items() if s not in held],
        targets={s: weights[s] for s in held if s in weights})


def test_two_months_on_a_small_account(env, monkeypatch):
    broker = env.broker
    broker.prices.update(PRICES)
    monkeypatch.setattr("trading_engine.globalConfig.STRATEGIES_ENABLED", [NAME])
    monkeypatch.setattr("trading_engine.globalConfig.STRATEGY_ALLOCATION", {NAME: 0.75})
    first = {"SPYM": 0.20, "QQQM": 0.20, "GLDM": 0.25, "SCHF": 0.05, "BIL": 0.30}
    env.engine.execute_rebalance_plan(rotation(first))
    equity = broker.get_account_info()["equity"]
    for symbol, weight in first.items():
        value = broker.book[symbol][0] * PRICES[symbol]
        assert value == pytest.approx(weight * 0.75 * equity, abs=PRICES[symbol])

    second = {"SPYM": 0.35, "GLDM": 0.10, "SCHE": 0.30, "BIL": 0.25}
    held = list(broker.book)
    env.engine.execute_rebalance_plan(rotation(second, held))
    before = len(broker.orders)
    assert set(broker.book) == set(second)
    for symbol, weight in second.items():
        value = broker.book[symbol][0] * PRICES[symbol]
        assert abs(value - weight * 0.75 * equity) <= max(PRICES[symbol], 0.2 * weight * 0.75 * equity)
    # Catch-up days repeat the plan without trading again.
    env.engine.execute_rebalance_plan(rotation(second, list(broker.book)))
    assert len(broker.orders) == before


def test_traded_funds_resolve_for_the_strategy():
    assert ETFRotationStrategy.name == NAME and len(TRADED_FUND) == 13
