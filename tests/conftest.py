"""Pytest configuration: import path, and isolation from the outside world.

The suite is hermetic by default. It must pass with no credentials, no
network, at any time of day and in any timezone, and it must never reach a
real broker or database:

* The developer's ``.env`` and exported credentials are ignored, so importing
  ``config`` can never pick up live keys or a real ``DATABASE_URL``.
* Every outbound socket is blocked. App code swallows most connection errors,
  so an attempt also *fails the test* that made it instead of being hidden.

A test that really needs the network is marked ``@pytest.mark.network`` and
runs unblocked only with ``RUN_LIVE_ORDER_TESTS=1`` (``make test-integration``).
"""
import os
import socket
import sys
from typing import List

import pytest

# Ensure the app directory is on the path so test files can import app modules.
_app_dir = os.path.join(os.path.dirname(__file__), '..', 'app')
if _app_dir not in sys.path:
    sys.path.insert(0, _app_dir)

LIVE_TESTS_ENABLED = os.getenv("RUN_LIVE_ORDER_TESTS", "").strip() == "1"

# Everything config.py / the app read from the environment that would make a
# test depend on whose machine it runs on.
_ENV_TO_CLEAR = (
    'ALPACA_DEV_PAPER_KEY', 'ALPACA_DEV_PAPER_SECRET',
    'ALPACA_QA_PAPER_KEY', 'ALPACA_QA_PAPER_SECRET',
    'ALPACA_LIVE_KEY', 'ALPACA_LIVE_SECRET',
    'DATABASE_URL', 'KEEP_ALIVE', 'HEALTH_PORT', 'SCHEDULE_TIME',
    'TRADING_HALTED', 'ALERT_URL', 'ALERT_HEARTBEAT_URL',
    'LIVE_TRADING', 'PAPER_TRADE',
)

# config.py builds its singleton at import time, so this must happen before
# any app module is imported (conftest is loaded before test collection).
os.environ['ENVIRONMENT'] = 'dev'
if not LIVE_TESTS_ENABLED:
    import dotenv
    dotenv.load_dotenv = lambda *_args, **_kwargs: False
    for _name in _ENV_TO_CLEAR:
        os.environ.pop(_name, None)


# ---------------------------------------------------------------------------
# Outbound network guard
# ---------------------------------------------------------------------------

class NetworkBlockedError(OSError):
    """An outbound connection was attempted by a test that may not make one."""


class _NetworkGuard:
    """Replaces the socket entry points; toggled per test by the hooks below."""

    def __init__(self) -> None:
        self.allowed = False
        self.attempts: List[str] = []
        self._connect = socket.socket.connect
        self._connect_ex = socket.socket.connect_ex
        self._getaddrinfo = socket.getaddrinfo

    def install(self) -> None:
        guard = self

        def connect(sock, address):
            guard.check(sock.family, address)
            return guard._connect(sock, address)

        def connect_ex(sock, address):
            guard.check(sock.family, address)
            return guard._connect_ex(sock, address)

        def getaddrinfo(host, *args, **kwargs):
            guard.check(None, host)
            return guard._getaddrinfo(host, *args, **kwargs)

        socket.socket.connect = connect  # type: ignore[method-assign]
        socket.socket.connect_ex = connect_ex  # type: ignore[method-assign]
        socket.getaddrinfo = getaddrinfo

    def check(self, family, address) -> None:
        # Unix sockets stay on this machine (asyncio, multiprocessing).
        # Loopback is blocked too: a local HTTPS proxy or a developer's local
        # Postgres are both ways out of the sandbox.
        if self.allowed or family == getattr(socket, 'AF_UNIX', object()):
            return
        self.attempts.append(repr(address))
        raise NetworkBlockedError(
            f"tests may not open network connections (tried {address!r}); stub "
            "the client, or mark the test with @pytest.mark.network")


_network_guard = _NetworkGuard()
_network_guard.install()


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "network: needs real network access; unblocked only when "
        "RUN_LIVE_ORDER_TESTS=1")


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_protocol(item):
    """Open the guard for opted-in tests (fixtures of any scope included)."""
    _network_guard.allowed = (
        LIVE_TESTS_ENABLED and item.get_closest_marker("network") is not None)
    try:
        return (yield)
    finally:
        _network_guard.allowed = False


@pytest.fixture(autouse=True)
def _fail_on_network_attempt():
    """Report swallowed connection attempts as a failure of this test."""
    _network_guard.attempts.clear()
    yield
    attempts = list(_network_guard.attempts)
    _network_guard.attempts.clear()
    if attempts:
        pytest.fail(
            "test attempted outbound network access: " + ", ".join(attempts))


# ---------------------------------------------------------------------------
# Healthy-by-default broker and database
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _storage_available_by_default(monkeypatch):
    """Tests run without a database: treat storage as available so the
    engine's "no entries while the DB is down" guard does not block them.
    Tests of that guard patch ``trading_engine._storage_available`` back."""
    import trading_engine  # pylint: disable=import-outside-toplevel
    monkeypatch.setattr(trading_engine, "_storage_available", lambda: True)


@pytest.fixture(autouse=True)
def _healthy_account_by_default(monkeypatch):
    """The shared data provider reports a healthy, flat-on-the-day account.

    The risk guard fails closed when account data is unavailable, which is
    always the case without credentials; every entry-order test would then be
    blocked before reaching the behaviour it checks (and with credentials it
    silently queried the real paper account). Tests of the guard itself build
    a ``RiskGuard`` or patch ``trading_engine.data_provider`` explicitly.
    """
    from config import globalConfig  # pylint: disable=import-outside-toplevel
    from data_provider import data_provider  # pylint: disable=import-outside-toplevel
    # Sizes must not depend on the risk settings config/dev.json ships with.
    monkeypatch.setattr(globalConfig, "DRAWDOWN_SELF_RECOVERY", False)
    monkeypatch.setattr(data_provider, "get_account_info", lambda: {
        'equity': 100_000.0,
        'last_equity': 100_000.0,
        'cash': 100_000.0,
        'buying_power': 100_000.0,
        'long_market_value': 0.0,
        'short_market_value': 0.0,
        'trading_blocked': False,
        'account_blocked': False,
        'trade_suspended_by_user': False,
    })
