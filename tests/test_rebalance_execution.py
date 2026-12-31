"""RebalancePlan execution against a fake broker and the real position book."""
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd
import pytest

from execution.rebalance import plan_resizes
from order import (generate_client_order_id, is_trim_order_id,
                   strategy_from_client_order_id)
from positions import PositionsManager
from strategies.base import LiveSignal, RebalancePlan
from test_positions_manager import FakeStorage
from trading_engine import TradingEngine

NAME = "momentum_rank"
PRICE = 100.0


class FakeBroker:
    """Market orders fill at once; ``cash_lag`` account reads until the
    proceeds of a sale are visible; ``slow`` symbols never fill by themselves."""

    def __init__(self, cash):
        self.cash = cash
        self.book, self.orders = {}, []
        self.prices, self.slow = {}, set()
        self.cash_lag, self._hidden = 0, []

    # -- trading client
    def submit_order(self, request):
        order = SimpleNamespace(
            id=f"o{len(self.orders) + 1}", symbol=request.symbol,
            side=request.side.value, qty=float(request.qty), status="new",
            filled_qty="0", filled_avg_price=None, filled_at=None,
            submitted_at=datetime.now(timezone.utc),
            client_order_id=request.client_order_id)
        self.orders.append(order)
        if request.symbol not in self.slow:
            self.fill(order)
        return order

    def fill(self, order, qty=None, status="filled"):
        qty = order.qty if qty is None else qty
        price = self.prices.get(order.symbol, PRICE)
        order.status, order.filled_qty = status, str(qty)
        order.filled_avg_price = str(price)
        order.filled_at = datetime.now(timezone.utc)
        held, avg = self.book.get(order.symbol, (0.0, 0.0))
        if order.side == "buy":
            avg = (held * avg + qty * price) / (held + qty)
            self.cash -= qty * price
            held += qty
        else:
            held -= qty
            if self.cash_lag:
                self._hidden.append([self.cash_lag, qty * price])
            else:
                self.cash += qty * price
        self.book[order.symbol] = (held, avg)
        if held == 0:
            del self.book[order.symbol]

    def get_order_by_id(self, order_id):
        return next(o for o in self.orders if o.id == order_id)

    def get_order_by_client_id(self, coid):
        raise LookupError("404")

    def get_orders(self, filter=None):  # pylint: disable=redefined-builtin
        return list(self.orders)

    # -- data provider
    def get_account_info(self):
        for item in list(self._hidden):
            item[0] -= 1
            if item[0] <= 0:
                self.cash += item[1]
                self._hidden.remove(item)
        value = sum(q * self.prices.get(s, PRICE)
                    for s, (q, _) in self.book.items())
        equity = self.cash + sum(v for _, v in self._hidden) + value
        return {"cash": self.cash, "equity": equity, "last_equity": equity,
                "buying_power": 2 * equity}

    def get_current_positions_df(self, raise_on_error=False):
        return pd.DataFrame(
            [{"symbol": s, "qty": q, "avg_entry_price": avg,
              "current_price": self.prices.get(s, PRICE), "market_value": 0}
             for s, (q, avg) in self.book.items()],
            columns=["symbol", "qty", "avg_entry_price", "current_price",
                     "market_value"])

    def get_filled_orders_for_symbol(self, symbol, limit=50):
        return pd.DataFrame([
            {**vars(o), "order_id": o.id, "filled_qty": float(o.filled_qty),
             "filled_avg_price": float(o.filled_avg_price or 0)}
            for o in reversed(self.orders) if o.symbol == symbol])

    def buys(self):
        return {o.symbol: o.qty for o in self.orders if o.side == "buy"}

    def sells(self):
        return [(o.symbol, o.qty) for o in self.orders if o.side == "sell"]


@pytest.fixture(name="env")
def _env(monkeypatch):
    """Strategy budget $10,000 of a $10,000 account; no cash reserve."""
    cfg = SimpleNamespace(
        MIN_CASH_PCT=0.0, STRATEGIES_ENABLED=[NAME],
        STRATEGY_ALLOCATION={NAME: 1.0}, MAX_DAILY_LOSS_PCT=0.03,
        MAX_DRAWDOWN_HALT_PCT=0.15, REBALANCE_CASH_WAIT_SECONDS=5)
    broker, store = FakeBroker(10_000.0), FakeStorage()
    clock = SimpleNamespace(now=0.0)

    def sleep(seconds):
        clock.now += seconds
    fake_time = SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep)
    monkeypatch.setattr("execution.rebalance.time", fake_time)
    monkeypatch.setattr("trading_engine.time", fake_time)
    data = Mock(wraps=None)
    for method in ("get_account_info", "get_current_positions_df",
                   "get_filled_orders_for_symbol"):
        setattr(data, method, getattr(broker, method))
    data.trading_client = broker
    data.get_entry_order_info.return_value = None
    data.get_active_orders.return_value = pd.DataFrame()
    monkeypatch.setattr("trading_engine.data_provider", data)
    with patch("trading_engine.globalConfig", cfg), \
            patch("trading_engine.storage") as storage:
        storage.load_session_metadata.return_value = []
        storage.load_unsettled_entries.return_value = []
        engine = TradingEngine()
        engine.enforce_rth_entries = False
        pm = PositionsManager(store, data)
        engine.set_positions_manager(pm)
        monkeypatch.setattr(engine, "_get_current_price",
                            lambda s: broker.prices.get(s, PRICE))
        yield SimpleNamespace(engine=engine, broker=broker, store=store, pm=pm,
                              cfg=cfg, clock=clock)


def plan(entries=(), exits=(), targets=None, slots=2, min_cash=0.0, **weights):
    result = RebalancePlan(
        strategy_name=NAME, exits=[(s, "rank_exit") for s in exits],
        entries=[LiveSignal(symbol=s, entry_price=PRICE, extra=(
            {"weight": weights[s]} if s in weights else {}))
                 for s in entries],
        slots=slots, min_cash_pct=min_cash)
    if targets is not None:
        result.targets = targets
    return result


def run(env, *args, **kw):
    return env.engine.execute_rebalance_plan(plan(*args, **kw))


# -- (a) buys use the cash that sells produced -------------------------------

def test_buys_wait_for_sale_proceeds(env):
    run(env, ["OLD1", "OLD2"])
    assert env.broker.cash == 0
    env.broker.cash_lag = 3
    summary = run(env, ["NEW1", "NEW2"], exits=["OLD1", "OLD2"])
    assert summary["errors"] == []
    assert set(env.broker.book) == {"NEW1", "NEW2"}
    assert env.broker.buys()["NEW1"] == 50


def test_buys_are_deferred_when_cash_never_arrives(env):
    run(env, ["OLD"], slots=1)
    env.broker.cash_lag = 10_000
    summary = run(env, ["NEW"], exits=["OLD"], slots=1)
    assert env.broker.buys() == {"OLD": 100}
    assert "NEW: entry failed (waiting for sale proceeds)" in summary["errors"]
    assert env.clock.now < 10                               # bounded
    env.broker.cash_lag, env.broker._hidden[0][0] = 0, 1    # cash lands
    assert run(env, ["NEW"], slots=1)["errors"] == []
    assert env.broker.buys()["NEW"] == 100


def test_unconfirmed_exit_does_not_fund_buys(env):
    run(env, ["OLD"], slots=1)
    env.broker.slow = {"OLD"}
    summary = run(env, ["NEW"], exits=["OLD"], slots=1)
    assert "NEW" not in env.broker.buys()
    assert any("entry failed" in e for e in summary["errors"])
    # the retry neither sells OLD again nor buys on imagined cash
    run(env, ["NEW"], slots=1)
    assert env.broker.sells() == [("OLD", 100)]
    assert "NEW" not in env.broker.buys()


def test_unconfirmed_exit_still_allows_fully_funded_buys(env):
    run(env, ["OLD"], slots=2)
    env.broker.slow = {"OLD"}
    assert run(env, ["NEW"], exits=["OLD"])["errors"] == []
    assert env.broker.buys()["NEW"] == 50


# -- (b) weights -------------------------------------------------------------

def test_entry_weight_overrides_slot_size(env):
    run(env, ["A", "B", "C"], slots=3, min_cash=0.1, A=0.5, B=0.2)
    assert env.broker.buys() == {"A": 50, "B": 20, "C": 30}


def test_entry_weight_falls_back_to_targets_and_bad_weight_is_skipped(env):
    run(env, ["A", "B", "C"], slots=3, targets={"A": 0.25}, B=float("nan"),
        C=-1)
    assert env.broker.buys() == {"A": 25}


def test_weights_cannot_exceed_the_budget(env):
    env.cfg.STRATEGY_ALLOCATION = {NAME: 0.5}
    run(env, ["A", "B"], A=0.8, B=0.8)
    assert env.broker.buys() == {"A": 40, "B": 10}


def test_expensive_name_is_skipped_not_the_whole_plan(env):
    env.broker.prices["LUX"] = 9_000.0
    run(env, ["LUX", "A"])
    assert env.broker.buys() == {"A": 50}


def test_exposure_multiplier_scales_entries(env):
    env.engine._risk_guard = Mock(
        exposure_multiplier=Mock(return_value=0.5),
        entry_block_reason=Mock(return_value=None))
    run(env, ["A"])
    assert env.broker.buys() == {"A": 25}


# -- (c) targets -------------------------------------------------------------

def test_band_leaves_small_drift_alone():
    pos = SimpleNamespace(symbol="A", quantity=55, current_price=100.0)
    assert plan_resizes([pos], {"A": 0.5}, 10_000, 0.2) == []
    assert [r.shares for r in plan_resizes([pos], {"A": 0.5}, 10_000, 0.05)] \
        == [-5]
    assert plan_resizes([pos], {"B": 0.5}, 10_000, 0.0) == []
    assert plan_resizes([pos], {"A": float("nan")}, 10_000, 0.0) == []
    assert [r.shares for r in plan_resizes([pos], {"A": 0}, 10_000, 0.2)] \
        == [-55]


def test_trim_and_add_keep_the_position_book_right(env):
    run(env, ["UP", "DOWN"], UP=0.5, DOWN=0.3)
    entry_ids = {s: m["entry_client_order_id"]
                 for s, m in env.store.metadata.items()}
    env.broker.prices = {"UP": 120.0, "DOWN": 90.0}
    # equity 6000 + 2700 + 2000 cash = 10,700
    summary = run(env, targets={"UP": 0.3, "DOWN": 0.6})
    assert summary["errors"] == [] and summary["positions_resized"] == 2
    assert env.broker.sells() == [("UP", 23)]               # -2790 / 120
    held = {p.symbol: p for p in env.pm.positions if not p.closed}
    assert held["UP"].quantity == 27 and held["UP"].entry_price == 100.0
    # DOWN: 30 @ 100 + 41 @ 90
    assert held["DOWN"].quantity == 71
    assert held["DOWN"].entry_price == pytest.approx((3000 + 41 * 90) / 71)
    for symbol, pos in held.items():
        assert pos.strategy_name == NAME
        assert pos.client_order_id == entry_ids[symbol]
        assert env.store.metadata[symbol]["quantity"] == pos.quantity
    (trim,) = env.store.closed
    assert (trim["symbol"], trim["quantity"], trim["exit_price"]) == (
        "UP", 23, 120.0)
    assert trim["realized_return"] == pytest.approx(0.2)
    assert trim["strategy_name"] == NAME
    # Idempotent: the same plan again trades nothing.
    orders = len(env.broker.orders)
    assert run(env, targets={"UP": 0.3, "DOWN": 0.6})["errors"] == []
    assert len(env.broker.orders) == orders
    # The final exit is its own closed trade, for the remaining shares.
    env.broker.prices["UP"] = 110.0
    run(env, exits=["UP"])
    final = env.store.closed[-1]
    assert (len(env.store.closed), final["quantity"], final["exit_price"]) == (
        2, 27, 110.0)
    assert final["realized_return"] == pytest.approx(0.1)


def test_trim_is_not_mistaken_for_the_exit_when_reconcile_finds_it(env):
    run(env, ["UP"], UP=0.5)
    env.broker.prices["UP"] = 120.0
    run(env, targets={"UP": 0.3})
    env.broker.prices["UP"] = 80.0                 # closed outside the engine
    env.broker.submit_order(SimpleNamespace(
        symbol="UP", qty=env.broker.book["UP"][0], client_order_id="manual",
        side=SimpleNamespace(value="sell")))
    env.pm.invalidate_reconciliation_cache()
    env.pm.get_and_reconcile_positions()
    assert env.store.closed[-1]["exit_price"] == 80.0


def test_slow_trim_is_recorded_later_and_never_repeated(env):
    run(env, ["UP"], UP=0.5)
    env.broker.prices["UP"] = 120.0
    env.broker.slow = {"UP"}
    targets = {"UP": 0.3}
    assert any("exit failed" in e for e in run(env, targets=targets)["errors"])
    assert any("resize unavailable" in e
               for e in run(env, targets=targets)["errors"])
    assert len(env.broker.sells()) == 1 and env.store.closed == []
    env.broker.fill(env.broker.orders[-1])
    env.engine.resolve_unsettled_entries()
    assert len(env.store.closed) == 1
    assert run(env, targets=targets)["errors"] == []
    assert len(env.broker.sells()) == 1


def test_partly_filled_trim_records_only_what_sold(env):
    run(env, ["UP"], UP=0.5)
    env.broker.prices["UP"] = 120.0
    env.broker.slow = {"UP"}
    run(env, targets={"UP": 0.3})
    env.broker.fill(env.broker.orders[-1], qty=4, status="canceled")
    env.engine.resolve_unsettled_entries()
    assert env.store.closed[0]["quantity"] == 4
    env.pm.get_and_reconcile_positions()
    assert env.pm.positions[0].quantity == 46


def test_trim_row_is_retried_when_the_store_is_down(env):
    run(env, ["UP"], UP=0.5)
    env.broker.prices["UP"] = 120.0
    env.store.fail_closed_save = True
    run(env, targets={"UP": 0.3})
    assert env.store.closed == []
    env.store.fail_closed_save = False
    env.pm.invalidate_reconciliation_cache()
    env.pm.get_and_reconcile_positions()
    assert len(env.store.closed) == 1


def test_halt_blocks_adds_but_not_trims(env):
    run(env, ["UP", "DOWN"], UP=0.5, DOWN=0.3)
    env.engine._risk_guard = Mock(
        exposure_multiplier=Mock(return_value=1.0),
        entry_block_reason=Mock(return_value="max drawdown halt"))
    summary = run(env, targets={"UP": 0.3, "DOWN": 0.5})
    assert env.broker.sells() == [("UP", 20)]
    assert env.broker.book["DOWN"][0] == 30
    assert any("drawdown" in e for e in summary["errors"])


def test_unmeasured_drawdown_does_not_force_sales(env):
    run(env, ["UP"], UP=0.5)
    env.engine._risk_guard = Mock(
        exposure_multiplier=Mock(return_value=0.25), exposure_known=False,
        entry_block_reason=Mock(return_value="unavailable"))
    run(env, targets={"UP": 0.5})
    assert env.broker.sells() == []


def test_other_strategies_holdings_are_not_resized(env):
    run(env, ["UP"], UP=0.5)
    env.store.metadata["UP"]["strategy_name"] = "rsi_mean_reversion"
    env.pm.invalidate_reconciliation_cache()
    run(env, targets={"UP": 0.1})
    assert env.broker.sells() == []


# -- (d) retries -------------------------------------------------------------

def test_unsettled_entry_keeps_its_slot_and_cash(env):
    env.engine._unsettled_entries = {"c": {
        "symbol": "A", "shares": 50, "order_id": "x",
        "opportunity": {"strategy_name": NAME, "entry_price": PRICE}}}
    summary = run(env, ["A", "B", "C"])
    assert env.broker.buys() == {"B": 50}
    assert any("A: entry failed" in e for e in summary["errors"])


def test_entry_left_unsettled_in_this_run_keeps_its_slot_and_cash(env):
    """Its spare must not be bought with the same cash: both could fill."""
    env.broker.slow = {"A"}
    env.broker.cancel_order_by_id = Mock()             # never takes effect
    summary = run(env, ["A", "B", "C"])
    assert env.broker.buys() == {"A": 50, "B": 50}
    assert len(summary["errors"]) == 1
    env.broker.fill(env.broker.orders[0])
    assert env.broker.cash == 0


def test_dry_run_places_nothing(env):
    run(env, ["UP"], UP=0.5)
    env.engine.dry_run = True
    orders = len(env.broker.orders)
    run(env, ["NEW"], targets={"UP": 0.1})
    assert len(env.broker.orders) == orders and env.store.closed == []


def test_trim_order_ids():
    trim = generate_client_order_id("VSH", "TRIM")
    assert is_trim_order_id(trim)
    assert not is_trim_order_id(generate_client_order_id("TRIM", "SELL"))
    assert not is_trim_order_id(None)
    assert strategy_from_client_order_id(trim) is None
