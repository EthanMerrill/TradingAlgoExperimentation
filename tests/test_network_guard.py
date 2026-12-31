"""The suite's own safety net: tests can never reach a broker or database."""
import os
import socket

import pytest

from config import globalConfig
from data_provider import DataProvider

LIVE = os.getenv("RUN_LIVE_ORDER_TESTS", "").strip() == "1"


@pytest.fixture
def expected_attempts(_fail_on_network_attempt):
    """Collect (and forgive) the connection attempts made by this test."""
    from conftest import _network_guard
    yield _network_guard.attempts
    _network_guard.attempts.clear()


@pytest.mark.parametrize("address", [
    ("192.0.2.1", 443),       # TEST-NET, a stand-in for the broker
    ("127.0.0.1", 5432),      # a developer's local Postgres
])
def test_connections_are_blocked_and_recorded(expected_attempts, address):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        with pytest.raises(OSError, match="may not open network connections"):
            sock.connect(address)
    assert expected_attempts == [repr(address)]


def test_dns_lookups_are_blocked(expected_attempts):
    with pytest.raises(OSError, match="may not open network connections"):
        socket.create_connection(("paper-api.alpaca.markets", 443), timeout=1)
    assert expected_attempts == ["'paper-api.alpaca.markets'"]


@pytest.mark.skipif(LIVE, reason="live runs keep the paper credentials")
def test_no_credentials_reach_the_app():
    assert globalConfig.ENVIRONMENT == "dev"
    assert not globalConfig.DATABASE_URL
    assert not any(globalConfig.get_alpaca_config()[key]
                   for key in ("api_key", "secret_key"))
    assert DataProvider().trading_client is None
