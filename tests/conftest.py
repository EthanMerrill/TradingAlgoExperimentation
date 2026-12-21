"""pytest configuration: add the app directory to the Python path."""
import os
import sys

# Ensure the app directory is on the path so test files can import app modules.
_app_dir = os.path.join(os.path.dirname(__file__), '..', 'app')
if _app_dir not in sys.path:
    sys.path.insert(0, _app_dir)


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _storage_available_by_default(monkeypatch):
    """Tests run without a database: treat storage as available so the
    engine's "no entries while the DB is down" guard does not block them.
    Tests of that guard patch ``trading_engine._storage_available`` back."""
    try:
        import trading_engine  # pylint: disable=import-outside-toplevel
    except Exception:  # pylint: disable=broad-exception-caught
        return
    monkeypatch.setattr(trading_engine, "_storage_available", lambda: True)
