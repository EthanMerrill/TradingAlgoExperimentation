"""An entry or exit must reach the broker at most once."""
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from positions import Position
from trading_engine import TradingEngine, TradingOpportunity


def opp(symbol="AAPL"):
    return TradingOpportunity(
        symbol=symbol, backtest_return=0.1, alpha=0.05, win_rate=0.9,
        entry_price=100.0, stop_loss_price=95.0, take_profit_price=110.0)


def position(symbol="AAPL", qty=5.0):
    return Position(
        symbol=symbol, quantity=qty, entry_price=100.0, current_price=100.0,
        current_rsi=0.0, entry_date=datetime.now(timezone.utc), alpha=0.0,
        rsi_period=14, rsi_lower=30, rsi_upper=70)


class LostReplyBroker:
    """Accepts every order, but the reply to the submit never arrives."""

    def __init__(self):
        self.orders = {}

    def submit_order(self, request):
        self.orders[request.client_order_id] = SimpleNamespace(
            id=f"id-{len(self.orders) + 1}", status="filled",
            client_order_id=request.client_order_id, symbol=request.symbol,
            filled_qty=str(request.qty), filled_avg_price="101.0")
        raise ConnectionError("connection reset by peer")

    def get_order_by_client_id(self, coid):
        if coid not in self.orders:
            raise LookupError("404")
        return self.orders[coid]

    def get_order_by_id(self, order_id):
        return next(o for o in self.orders.values() if o.id == order_id)


@pytest.fixture(name="engine")
def _engine():
    with patch("trading_engine.data_provider"), \
            patch("trading_engine.storage") as storage:
        engine = TradingEngine()
        engine._positions_manager = Mock(positions=[])
        engine._risk_guard = Mock(
            entry_block_reason=Mock(return_value=None),
            exposure_multiplier=Mock(return_value=1.0))
        engine.enforce_rth_entries = False
        engine._unsettled_loaded = True
        engine.storage = storage
        yield engine


def test_entry_whose_submit_reply_was_lost_is_recorded(engine):
    broker = engine.trading_client = LostReplyBroker()
    with patch.object(engine, "place_oco_close_order", return_value=True) as oco:
        assert engine.place_buy_order(opp(), 5)
    assert len(broker.orders) == 1
    recorded = engine._positions_manager.open_position.call_args[0][0]
    assert (recorded.quantity, recorded.entry_price) == (5.0, 101.0)
    oco.assert_called_once()


def test_exit_whose_submit_reply_was_lost_is_followed(engine):
    broker = engine.trading_client = LostReplyBroker()
    assert engine.close_position_at_market(position(), "test")
    assert len(broker.orders) == 1
    engine._positions_manager.close_position.assert_called_once_with(
        "AAPL", exit_price=101.0)


def test_lost_reply_is_found_even_if_the_first_lookup_fails_too(engine):
    broker = engine.trading_client = LostReplyBroker()
    engine.LOST_SUBMIT_LOOKUP_DELAYS = (0,)
    lookup, failures = broker.get_order_by_client_id, [ConnectionError("down")]

    def flaky(coid):
        if coid in broker.orders and failures:
            raise failures.pop()
        return lookup(coid)
    broker.get_order_by_client_id = flaky
    with patch.object(engine, "place_oco_close_order", return_value=True):
        assert engine.place_buy_order(opp(), 5)
    assert len(broker.orders) == 1


def test_real_rejection_still_fails(engine):
    engine.trading_client = Mock()
    engine.trading_client.submit_order.side_effect = RuntimeError("rejected")
    engine.trading_client.get_order_by_client_id.side_effect = LookupError("404")
    assert not engine.place_buy_order(opp(), 5)
    engine._positions_manager.open_position.assert_not_called()


def test_symbol_already_held_is_not_bought_again(engine):
    """A queued entry retried after its first order filled late."""
    engine._positions_manager.positions = [position()]
    summary = {"orders_placed": 0, "new_positions": 0, "positions_exited": 0}
    with patch.object(engine, "calculate_position_sizes",
                      side_effect=lambda ops: [(o, 5) for o in ops]), \
            patch.object(engine, "place_buy_order", return_value=True) as buy:
        engine._execute_purchases(summary, [opp("AAPL"), opp("MSFT")])
    assert [c.args[0].symbol for c in buy.call_args_list] == ["MSFT"]


def test_symbol_with_unsettled_entry_is_not_bought_again(engine):
    engine.trading_client = Mock()
    engine._unsettled_entries = {"c1": {"symbol": "AAPL", "order_id": "o1"}}
    assert not engine.place_buy_order(opp(), 5)
    engine.trading_client.submit_order.assert_not_called()
    assert "unsettled" in engine._last_order_error


def test_unreadable_cancel_status_goes_on_the_watch_list(engine):
    """The API is down after the cancel: the entry may still fill."""
    engine.trading_client = Mock()
    engine.trading_client.submit_order.return_value = SimpleNamespace(id="o1")
    engine.trading_client.get_order_by_id.side_effect = ConnectionError("down")
    engine.ENTRY_FILL_WAIT_SECONDS = 0
    with patch.object(engine, "_entry_cancel_settle_seconds", return_value=0.05), \
            patch.object(engine, "_make_unique_client_order_id",
                         return_value="AAPL-1"):
        assert not engine.place_buy_order(opp(), 5)
    assert engine._unsettled_entries["AAPL-1"]["order_id"] == "o1"
