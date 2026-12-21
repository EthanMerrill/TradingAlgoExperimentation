#!/usr/bin/env python3
"""Unit tests for the order model and client_order_id generator."""
import os
import sys
import unittest
from datetime import datetime

# Add the app directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'app'))

from order import (  # noqa: E402
    Order,
    TERMINAL_ORDER_STATUSES,
    generate_client_order_id,
    strategy_from_client_order_id,
)


class TestStrategyCodeInClientOrderId(unittest.TestCase):
    """The entry's strategy rides in its client_order_id (broker-side)."""

    def test_strategy_prefix_round_trips(self):
        when = datetime(2026, 12, 21, 9, 39, 14, 868000)
        for name, code in (("momentum_rank", "MR"),
                           ("rsi_mean_reversion", "RSI")):
            cid = generate_client_order_id("VSH", "BUY", when, strategy=name)
            self.assertTrue(cid.startswith(f"{code}_VSH-BUY-"), cid)
            self.assertEqual(strategy_from_client_order_id(cid), name)

    def test_dotted_symbol_keeps_prefix(self):
        cid = generate_client_order_id("BRK.B", "BUY", strategy="momentum_rank")
        self.assertEqual(strategy_from_client_order_id(cid), "momentum_rank")

    def test_unknown_strategy_gets_no_prefix(self):
        cid = generate_client_order_id("AAPL", "BUY", strategy="test_sig_a")
        self.assertTrue(cid.startswith("AAPL-BUY-"))
        self.assertIsNone(strategy_from_client_order_id(cid))

    def test_legacy_and_foreign_ids_are_unattributed(self):
        for cid in (None, "", "VSH-BUY-20261221093914", "MR-BUY-1",
                    "BRK.B-BUY-1", "c57f44d0-f44a-48fd-845b-380697",
                    "XX_AAPL-BUY-1"):
            self.assertIsNone(strategy_from_client_order_id(cid), cid)


class TestGenerateClientOrderId(unittest.TestCase):
    """Tests for generate_client_order_id."""

    def test_sanitizes_symbol_and_side(self):
        cid = generate_client_order_id(
            "BRK.B", "buy", datetime(2026, 8, 13, 12, 0, 0, 123456))
        self.assertIn("BRK.B-BUY-", cid)
        self.assertNotIn(" ", cid)
        self.assertNotIn("$", cid)

    def test_length_within_alpaca_limit(self):
        cid = generate_client_order_id("A" * 80, "SELL")
        self.assertLessEqual(len(cid), 48)

    def test_suffix_appended(self):
        cid = generate_client_order_id(
            "AAPL", "SELL", datetime(2026, 1, 1), suffix=2)
        self.assertTrue(cid.endswith("-2"))

    def test_default_timestamp(self):
        cid = generate_client_order_id("AAPL", "BUY")
        self.assertIn("AAPL-BUY-", cid)

    def test_deterministic_given_timestamp(self):
        ts = datetime(2026, 8, 13, 12, 0, 0, 123456)
        self.assertEqual(
            generate_client_order_id("AAPL", "BUY", ts),
            generate_client_order_id("AAPL", "BUY", ts),
        )


class _FakeEnum:
    """Minimal enum stand-in with a .value attribute."""

    value = "LIMIT"


class TestOrderDataclass(unittest.TestCase):
    """Tests for the Order dataclass."""

    def test_normalizes_enum_values_to_lowercase_strings(self):
        o = Order(
            client_order_id="abc",
            symbol="AAPL",
            side=_FakeEnum,
            qty=5.0,
            order_type=_FakeEnum,
            order_class=_FakeEnum,
            status=_FakeEnum,
        )
        self.assertEqual(o.side, "limit")
        self.assertEqual(o.order_type, "limit")
        self.assertEqual(o.order_class, "limit")
        self.assertEqual(o.status, "limit")

    def test_is_terminal(self):
        o = Order(client_order_id="abc", symbol="AAPL", side="buy",
                  qty=1, status="filled")
        self.assertTrue(o.is_terminal)
        o2 = Order(client_order_id="def", symbol="AAPL", side="buy",
                   qty=1, status="new")
        self.assertFalse(o2.is_terminal)

    def test_terminal_statuses_include_expected_values(self):
        self.assertIn("filled", TERMINAL_ORDER_STATUSES)
        self.assertIn("canceled", TERMINAL_ORDER_STATUSES)
        self.assertIn("cancelled", TERMINAL_ORDER_STATUSES)
        self.assertIn("pending_cancel", TERMINAL_ORDER_STATUSES)


if __name__ == '__main__':
    unittest.main()
