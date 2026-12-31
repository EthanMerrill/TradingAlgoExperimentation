"""The universe filter must fail closed when snapshots are unavailable."""
import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

import data_provider as mod  # noqa: E402

LIMITS = SimpleNamespace(MIN_PRICE=15.0, MAX_PRICE=1000.0, MIN_VOLUME=100, MAX_VOLUME=None,
                         MIN_DOLLAR_VOLUME=10_000)
GOOD = {"latest_trade": {"price": 50.0}, "previous_daily_bar": {"volume": 1000}}
PENNY = {"latest_trade": {"price": 0.5}, "previous_daily_bar": {"volume": 1e6}}


@pytest.fixture
def provider(monkeypatch):
    monkeypatch.setattr(mod, "globalConfig", LIMITS)
    monkeypatch.setattr(mod.time, "sleep", lambda _s: None)
    p = mod.DataProvider.__new__(mod.DataProvider)
    p._rate_limit_delay = 0
    p._historical_client = Mock()
    monkeypatch.setattr(mod.DataProvider, "historical_client", property(lambda self: self._historical_client))
    return p


def test_failed_batch_is_retried(provider):
    provider._historical_client.get_stock_snapshot.side_effect = [OSError("x"), {"A": GOOD, "B": PENNY}]
    assert provider._filter_symbols_by_price(["A", "B"]) == ["A"]


def test_unavailable_batch_is_left_out(provider, monkeypatch):
    monkeypatch.setattr(mod, "SNAPSHOT_BATCH_SIZE", 1)
    provider._historical_client.get_stock_snapshot.side_effect = lambda r: (
        {"A": GOOD} if r.symbol_or_symbols == ["A"] else 1 / 0)
    assert provider._filter_symbols_by_price(["A", "B"]) == ["A"]
