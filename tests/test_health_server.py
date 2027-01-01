#!/usr/bin/env python3
"""Unit tests for the Flask health server and dashboard endpoints."""
import json
import os
import sys
import unittest
from datetime import datetime
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

# Add app path before imports.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'app'))

from health_server import create_app, _df_row_to_dict  # noqa: E402


class TestHealthEndpoint(unittest.TestCase):
    """Tests for the unauthenticated /health endpoint."""

    def setUp(self):
        self.app = create_app(shared_state={
            'last_result': {
                'status': 'success',
                'trading_summary': {'trades': 3, 'pnl': 150.0},
                'backtest_count': 42,
                'duration': 123.4,
            },
        })
        self.client = self.app.test_client()

    def test_health_returns_200(self):
        """GET /health should return 200 OK."""
        resp = self.client.get('/health')
        self.assertEqual(resp.status_code, 200)

    def test_health_returns_json(self):
        """GET /health should return JSON with expected keys."""
        resp = self.client.get('/health')
        data = resp.get_json()
        self.assertEqual(data['status'], 'idle')
        self.assertEqual(data['last_run_status'], 'success')
        self.assertEqual(data['last_run_backtest_count'], 42)
        self.assertEqual(data['last_run_duration_seconds'], 123.4)

    def test_health_reports_db_connection(self):
        """/health says whether the database is reachable (2026-12-21: dev
        ran 10 days without its DB and nothing surfaced it)."""
        for available, expected in ((True, True), (False, False)):
            storage = Mock()
            storage.is_available.return_value = available
            client = create_app(shared_state=None,
                                storage_backend=storage).test_client()
            self.assertIs(client.get('/health').get_json()['db_connected'],
                          expected)
        no_storage = create_app(shared_state=None).test_client()
        self.assertFalse(no_storage.get('/health').get_json()['db_connected'])

    def test_health_reports_the_mode_the_broker_client_uses(self):
        """The dashboard badge must never say PAPER while trading live."""
        for live in (True, False):
            with patch('health_server.globalConfig.LIVE_TRADING', live), \
                    patch.dict('os.environ', {'PAPER_TRADE': 'true'}):
                for state in (None, {'last_result': {'status': 'success'}}):
                    app = create_app(storage_backend=None, shared_state=state)
                    data = app.test_client().get('/health').get_json()
                    self.assertIs(data['paper_trade'], not live)

    def test_health_no_auth_required(self):
        """GET /health should work without any Authorization header."""
        resp = self.client.get('/health')
        self.assertEqual(resp.status_code, 200)

    def test_health_with_no_result_shows_running(self):
        """GET /health without shared_state should show 'running' status."""
        app = create_app(shared_state=None)
        client = app.test_client()
        resp = client.get('/health')
        data = resp.get_json()
        self.assertEqual(data['status'], 'running')


class TestApiPositionsEndpoint(unittest.TestCase):
    """Tests for the authenticated /api/positions endpoint."""

    def _build_df(self, rows):
        """Build a DataFrame with the storage schema from a list of dicts."""
        return pd.DataFrame(rows)

    def _make_open_row(self):
        return {
            'symbol': 'AAPL',
            'shares': 100.0,
            'entry_price': 150.0,
            'current_price': 155.0,
            'current_rsi': 45.0,
            'entry_date': pd.Timestamp('2025-06-14'),
            'alpha': 0.12,
            'rsi_period': 14,
            'rsi_lower': 30,
            'rsi_upper': 70,
            'stop_loss_price': 142.5,
            'take_profit_price': 172.5,
            'closed': False,
            'exit_date': pd.NaT,
            'exit_price': np.nan,
            'realized_return': np.nan,
        }

    def _make_closed_row(self):
        return {
            'symbol': 'TSLA',
            'shares': 50.0,
            'entry_price': 800.0,
            'current_price': 850.0,
            'current_rsi': 40.0,
            'entry_date': pd.Timestamp('2025-06-10'),
            'alpha': 0.08,
            'rsi_period': 14,
            'rsi_lower': 30,
            'rsi_upper': 70,
            'stop_loss_price': np.nan,
            'take_profit_price': np.nan,
            'closed': True,
            'exit_date': pd.Timestamp('2025-06-15'),
            'exit_price': 820.0,
            'realized_return': 0.025,
        }

    def setUp(self):
        self.open_row = self._make_open_row()
        self.closed_row = self._make_closed_row()
        self.full_df = self._build_df([self.open_row, self.closed_row])

        self.mock_storage = Mock()
        self.mock_storage.list_position_files.return_value = [
            'positions_20250710.csv']
        self.mock_storage.get_latest_position_file.return_value = 'positions_20250710.csv'
        self.mock_storage.load_position_entries.return_value = self.full_df
        self.mock_storage.get_latest_positions_df.return_value = self.full_df

        self.app = create_app(storage_backend=self.mock_storage)
        self.client = self.app.test_client()

        self._orig_password = os.environ.get('DASHBOARD_PASSWORD')
        os.environ['DASHBOARD_PASSWORD'] = 'testpass'

    def tearDown(self):
        if self._orig_password is not None:
            os.environ['DASHBOARD_PASSWORD'] = self._orig_password
        else:
            os.environ.pop('DASHBOARD_PASSWORD', None)

    def _auth_headers(self):
        import base64
        credentials = base64.b64encode(b'admin:testpass').decode('utf-8')
        return {'Authorization': f'Basic {credentials}'}

    # ── Auth tests ──

    def test_positions_returns_401_without_auth(self):
        """GET /api/positions without auth should return 401."""
        resp = self.client.get('/api/positions')
        self.assertEqual(resp.status_code, 401)

    def test_positions_returns_401_with_wrong_password(self):
        """GET /api/positions with wrong password should return 401."""
        import base64
        creds = base64.b64encode(b'admin:wrongpass').decode('utf-8')
        resp = self.client.get('/api/positions',
                               headers={'Authorization': f'Basic {creds}'})
        self.assertEqual(resp.status_code, 401)

    def test_positions_returns_401_with_wrong_username(self):
        """GET /api/positions with wrong username should return 401."""
        import base64
        creds = base64.b64encode(b'user:testpass').decode('utf-8')
        resp = self.client.get('/api/positions',
                               headers={'Authorization': f'Basic {creds}'})
        self.assertEqual(resp.status_code, 401)

    def test_positions_returns_200_with_valid_auth(self):
        """GET /api/positions with valid auth should return 200."""
        resp = self.client.get('/api/positions', headers=self._auth_headers())
        self.assertEqual(resp.status_code, 200)

    def test_positions_returns_503_when_password_unset(self):
        """GET /api/positions should return 503 when DASHBOARD_PASSWORD is unset."""
        os.environ.pop('DASHBOARD_PASSWORD', None)
        resp = self.client.get('/api/positions')
        self.assertEqual(resp.status_code, 503)
        data = resp.get_json()
        self.assertIn('DASHBOARD_PASSWORD', data.get('error', ''))

    # ── Data tests ──

    def test_positions_returns_array(self):
        """GET /api/positions should return a JSON array."""
        resp = self.client.get('/api/positions', headers=self._auth_headers())
        data = resp.get_json()
        self.assertIsInstance(data, list)

    def test_positions_returns_all(self):
        """GET /api/positions should return all positions."""
        resp = self.client.get('/api/positions', headers=self._auth_headers())
        data = resp.get_json()
        self.assertEqual(len(data), 2)

    def test_positions_open_and_closed_both_present(self):
        """All positions should be present regardless of open/closed status."""
        resp = self.client.get('/api/positions', headers=self._auth_headers())
        data = resp.get_json()
        symbols = [row['symbol'] for row in data]
        self.assertIn('AAPL', symbols)
        self.assertIn('TSLA', symbols)

    def test_positions_has_expected_fields(self):
        """Each position should have the expected fields."""
        resp = self.client.get('/api/positions',
                               headers=self._auth_headers())
        data = resp.get_json()
        pos = next(p for p in data if p['symbol'] == 'AAPL')
        self.assertEqual(pos['symbol'], 'AAPL')
        self.assertEqual(pos['quantity'], 100.0)
        self.assertEqual(pos['entry_price'], 150.0)
        self.assertEqual(pos['current_price'], 155.0)
        self.assertEqual(pos['current_rsi'], 45.0)
        self.assertEqual(pos['side'], 'long')
        self.assertFalse(pos['closed'])

    def test_positions_closed_has_exit_fields(self):
        """Closed positions should include exit-related fields."""
        resp = self.client.get('/api/positions',
                               headers=self._auth_headers())
        data = resp.get_json()
        # Find the closed position (TSLA)
        pos = next(p for p in data if p['symbol'] == 'TSLA')
        self.assertTrue(pos['closed'])
        self.assertEqual(pos['symbol'], 'TSLA')
        self.assertIsNotNone(pos['exit_date'])
        self.assertEqual(pos['exit_price'], 820.0)
        self.assertEqual(pos['realized_return'], 0.025)

    def test_positions_serializes_datetimes(self):
        """Datetime fields should be serialized as ISO 8601 strings."""
        resp = self.client.get('/api/positions',
                               headers=self._auth_headers())
        data = resp.get_json()
        pos = data[0]
        self.assertIsInstance(pos['entry_date'], str)
        # Should be parseable back to datetime
        parsed = datetime.fromisoformat(pos['entry_date'])
        self.assertIsInstance(parsed, datetime)
        parsed = datetime.fromisoformat(pos['entry_date'])
        self.assertIsInstance(parsed, datetime)

    def test_positions_open_from_broker_closed_from_closed_trades(self):
        """Open rows = broker + metadata; closed rows = closed_trades; the
        stale snapshot is not consulted for what is open."""
        from unittest.mock import Mock as _M
        storage = _M()
        storage.get_latest_positions_df.return_value = self.full_df
        storage.load_position_metadata.return_value = [{
            'symbol': 'AAPL', 'strategy_name': 'momentum',
            'stop_loss_price': 140.0, 'take_profit_price': 170.0,
            'entry_date': pd.Timestamp('2025-06-01', tz='UTC')}]
        storage.load_closed_trades.return_value = [{
            'symbol': 'TSLA', 'side': 'short', 'quantity': 3.0,
            'entry_price': 800.0, 'exit_price': 780.0,
            'entry_date': pd.Timestamp('2025-06-01', tz='UTC'),
            'exit_date': pd.Timestamp('2025-06-05', tz='UTC'),
            'realized_return': 0.025, 'exit_reason': 'oco_filled',
            'exit_price_estimated': True, 'strategy_name': 'x'}]
        dp = _M()
        dp.get_current_positions_df.return_value = pd.DataFrame([
            {'symbol': 'AAPL', 'qty': 7.0, 'avg_entry_price': 151.0,
             'current_price': 153.0, 'market_value': 1071.0},
            {'symbol': 'NVOC', 'qty': -2.0, 'avg_entry_price': 10.0,
             'current_price': 9.0, 'market_value': -18.0}])
        client = create_app(storage_backend=storage,
                            data_provider=dp).test_client()
        resp = client.get('/api/positions', headers=self._auth_headers())
        rows = {r['symbol']: r for r in resp.get_json()}
        self.assertEqual(set(rows), {'AAPL', 'NVOC', 'TSLA'})
        self.assertFalse(rows['AAPL']['closed'])
        self.assertEqual(rows['AAPL']['quantity'], 7.0)
        self.assertEqual(rows['AAPL']['strategy_name'], 'momentum')
        self.assertEqual(rows['NVOC']['side'], 'short')
        self.assertEqual(rows['NVOC']['strategy_name'], 'unattributed')
        self.assertTrue(rows['TSLA']['closed'])
        self.assertEqual(rows['TSLA']['exit_price'], 780.0)
        self.assertTrue(rows['TSLA']['exit_price_estimated'])
        self.assertEqual(rows['TSLA']['side'], 'short')

    def test_closed_trade_without_exit_price_is_not_filled_from_entry(self):
        """A closed trade with no recorded exit shows exit/current/return as
        unknown, not entry = exit = current with a 0% return."""
        from unittest.mock import Mock as _M
        storage = _M()
        storage.load_position_metadata.return_value = []
        storage.load_closed_trades.return_value = [{
            'symbol': 'BEDY', 'side': 'long', 'quantity': 27.0,
            'entry_price': 29.63, 'exit_price': None,
            'entry_date': pd.Timestamp('2026-09-09', tz='UTC'),
            'exit_date': pd.Timestamp('2026-09-25', tz='UTC'),
            'realized_return': None, 'exit_reason': 'max_hold_days',
            'exit_price_estimated': True, 'strategy_name': 'x'}]
        dp = _M()
        dp.get_current_positions_df.return_value = pd.DataFrame()
        client = create_app(storage_backend=storage,
                            data_provider=dp).test_client()
        (row,) = client.get('/api/positions',
                            headers=self._auth_headers()).get_json()
        self.assertEqual(row['entry_price'], 29.63)
        self.assertIsNone(row['exit_price'])
        self.assertIsNone(row['current_price'])
        self.assertIsNone(row['realized_return'])
        self.assertTrue(row['exit_price_estimated'])

    def test_positions_falls_back_to_snapshot_when_broker_fails(self):
        from unittest.mock import Mock as _M
        dp = _M()
        dp.get_current_positions_df.side_effect = RuntimeError('down')
        client = create_app(storage_backend=self.mock_storage,
                            data_provider=dp).test_client()
        resp = client.get('/api/positions', headers=self._auth_headers())
        self.assertEqual(resp.status_code, 200)
        symbols = {r['symbol'] for r in resp.get_json()}
        self.assertEqual(symbols, {'AAPL', 'TSLA'})

    def test_positions_none_storage_returns_503(self):
        """When storage_backend is None, return 503."""
        app = create_app(storage_backend=None)
        client = app.test_client()
        os.environ['DASHBOARD_PASSWORD'] = 'testpass'
        import base64
        creds = base64.b64encode(b'admin:testpass').decode('utf-8')
        resp = client.get('/api/positions',
                          headers={'Authorization': f'Basic {creds}'})
        self.assertEqual(resp.status_code, 503)


class TestDashboardHtmlEndpoint(unittest.TestCase):
    """Tests for the dashboard HTML endpoint."""

    def setUp(self):
        # Frontend dir isn't available during tests, but we can test auth
        self._orig_password = os.environ.get('DASHBOARD_PASSWORD')

    def tearDown(self):
        if self._orig_password is not None:
            os.environ['DASHBOARD_PASSWORD'] = self._orig_password
        else:
            os.environ.pop('DASHBOARD_PASSWORD', None)

    def test_index_returns_401_without_auth(self):
        """GET / without auth should return 401."""
        os.environ['DASHBOARD_PASSWORD'] = 'testpass'
        app = create_app()
        client = app.test_client()
        resp = client.get('/')
        self.assertEqual(resp.status_code, 401)

    def test_index_returns_503_when_password_unset(self):
        """GET / should return 503 when DASHBOARD_PASSWORD is unset."""
        os.environ.pop('DASHBOARD_PASSWORD', None)
        app = create_app()
        client = app.test_client()
        resp = client.get('/')
        self.assertEqual(resp.status_code, 503)


class TestDfRowToDict(unittest.TestCase):
    """Tests for the _df_row_to_dict helper."""

    def test_normalizes_shares_to_quantity(self):
        """Storage column 'shares' should be mapped to 'quantity'."""
        row = pd.Series({
            'symbol': 'AAPL', 'shares': 100.0, 'entry_price': 150.0,
            'current_price': 155.0, 'current_rsi': 45.0,
            'entry_date': pd.Timestamp('2025-06-14'),
            'alpha': 0.12, 'rsi_period': 14, 'rsi_lower': 30, 'rsi_upper': 70,
            'stop_loss_price': 142.5, 'take_profit_price': 172.5,
            'closed': False,
            'exit_date': pd.NaT, 'exit_price': np.nan, 'realized_return': np.nan,
        })
        result = _df_row_to_dict(row)
        self.assertEqual(result['symbol'], 'AAPL')
        self.assertEqual(result['quantity'], 100.0)
        self.assertNotIn('shares', result)
        self.assertEqual(result['side'], 'long')
        self.assertIsInstance(result['entry_date'], str)

    def test_derives_short_side(self):
        """Negative shares should derive side='short'."""
        row = pd.Series({
            'symbol': 'TSLA', 'shares': -50.0, 'entry_price': 800.0,
            'current_price': 780.0, 'current_rsi': 65.0,
            'entry_date': pd.Timestamp('2025-06-14'),
            'alpha': 0.08, 'rsi_period': 14, 'rsi_lower': 30, 'rsi_upper': 70,
            'stop_loss_price': np.nan, 'take_profit_price': np.nan,
            'closed': False,
            'exit_date': pd.NaT, 'exit_price': np.nan, 'realized_return': np.nan,
        })
        result = _df_row_to_dict(row)
        self.assertEqual(result['side'], 'short')
        self.assertEqual(result['quantity'], -50.0)

    def test_preserves_existing_side(self):
        """If 'side' is already in the row, keep it."""
        row = pd.Series({
            'symbol': 'MSFT', 'shares': 200.0, 'side': 'long',
            'entry_price': 400.0, 'current_price': 420.0, 'current_rsi': 55.0,
            'entry_date': pd.Timestamp('2025-05-01'),
            'alpha': 0.15, 'rsi_period': 14, 'rsi_lower': 30, 'rsi_upper': 70,
            'stop_loss_price': np.nan, 'take_profit_price': np.nan,
            'closed': True, 'exit_date': pd.Timestamp('2025-06-01'),
            'exit_price': 430.0, 'realized_return': 0.075,
        })
        result = _df_row_to_dict(row)
        self.assertEqual(result['side'], 'long')
        self.assertTrue(result['closed'])

    def test_handles_nan_values(self):
        """NaN values should be converted to None."""
        row = pd.Series({
            'symbol': 'XYZ', 'shares': 10.0, 'entry_price': 50.0,
            'current_price': 55.0, 'current_rsi': 30.0,
            'entry_date': pd.Timestamp('2025-01-01'),
            'alpha': np.nan, 'rsi_period': 14, 'rsi_lower': 30, 'rsi_upper': 70,
            'stop_loss_price': np.nan, 'take_profit_price': np.nan,
            'closed': False, 'exit_date': pd.NaT,
            'exit_price': np.nan, 'realized_return': np.nan,
        })
        result = _df_row_to_dict(row)
        self.assertIsNone(result['alpha'])
        self.assertIsNone(result['stop_loss_price'])
        self.assertIsNone(result['exit_price'])

    def test_adds_exit_reason_when_missing(self):
        """exit_reason should default to None when absent (legacy snapshots)."""
        row = pd.Series({
            'symbol': 'ABC', 'shares': 1.0, 'entry_price': 10.0,
            'current_price': 12.0, 'current_rsi': 50.0,
            'entry_date': pd.Timestamp('2025-01-01'),
            'alpha': 0.0, 'rsi_period': 14, 'rsi_lower': 30, 'rsi_upper': 70,
            'stop_loss_price': np.nan, 'take_profit_price': np.nan,
            'closed': False, 'exit_date': pd.NaT,
            'exit_price': np.nan, 'realized_return': np.nan,
        })
        result = _df_row_to_dict(row)
        self.assertIsNone(result['exit_reason'])

    def test_nat_exit_date_becomes_none(self):
        """pd.NaT must serialize as None — never the literal string 'NaT'.

        pd.NaT is an instance of datetime, so an NA check that only looks for
        pd.NA/NaN lets it reach isoformat() and emit the string 'NaT', which
        is invalid for any JSON consumer (the frontend masked this bug).
        """
        row = pd.Series({
            'symbol': 'ABC', 'shares': 1.0, 'entry_price': 10.0,
            'current_price': 12.0, 'current_rsi': 50.0,
            'entry_date': pd.Timestamp('2025-01-01'),
            'alpha': 0.0, 'rsi_period': 14, 'rsi_lower': 30, 'rsi_upper': 70,
            'stop_loss_price': np.nan, 'take_profit_price': np.nan,
            'closed': False, 'exit_date': pd.NaT,
            'exit_price': np.nan, 'realized_return': np.nan,
        })
        result = _df_row_to_dict(row)
        self.assertIsNone(result['exit_date'])
        self.assertNotEqual(result['exit_date'], 'NaT')
        # entry_date is a real timestamp and must still serialize
        self.assertIsInstance(result['entry_date'], str)

    def test_non_finite_floats_become_none(self):
        """±Infinity must be normalized to None (Flask can't serialize it)."""
        row = pd.Series({
            'symbol': 'ABC', 'shares': 1.0, 'entry_price': 10.0,
            'current_price': 12.0, 'current_rsi': 50.0,
            'entry_date': pd.Timestamp('2025-01-01'),
            'alpha': float('inf'), 'rsi_period': 14,
            'rsi_lower': 30, 'rsi_upper': 70,
            'stop_loss_price': float('-inf'), 'take_profit_price': np.nan,
            'closed': False, 'exit_date': pd.NaT,
            'exit_price': np.nan, 'realized_return': np.nan,
        })
        result = _df_row_to_dict(row)
        self.assertIsNone(result['alpha'])
        self.assertIsNone(result['stop_loss_price'])
        # The whole row must be JSON-serializable (no NaN/Infinity literals)
        json.dumps(result)

    def test_closed_string_to_bool_true(self):
        """CSV string 'True' should become Python bool True."""
        row = pd.Series({
            'symbol': 'AAPL', 'shares': 100.0, 'entry_price': 150.0,
            'current_price': 155.0, 'current_rsi': 45.0,
            'entry_date': pd.Timestamp('2025-06-14'),
            'alpha': 0.12, 'rsi_period': 14, 'rsi_lower': 30, 'rsi_upper': 70,
            'stop_loss_price': 142.5, 'take_profit_price': 172.5,
            'closed': 'True', 'exit_date': pd.NaT,
            'exit_price': np.nan, 'realized_return': np.nan,
        })
        result = _df_row_to_dict(row)
        self.assertIs(result['closed'], True)
        self.assertIsInstance(result['closed'], bool)

    def test_closed_string_to_bool_false(self):
        """CSV string 'False' should become Python bool False."""
        row = pd.Series({
            'symbol': 'AAPL', 'shares': 100.0, 'entry_price': 150.0,
            'current_price': 155.0, 'current_rsi': 45.0,
            'entry_date': pd.Timestamp('2025-06-14'),
            'alpha': 0.12, 'rsi_period': 14, 'rsi_lower': 30, 'rsi_upper': 70,
            'stop_loss_price': 142.5, 'take_profit_price': 172.5,
            'closed': 'False', 'exit_date': pd.NaT,
            'exit_price': np.nan, 'realized_return': np.nan,
        })
        result = _df_row_to_dict(row)
        self.assertIs(result['closed'], False)
        self.assertIsInstance(result['closed'], bool)

    def test_closed_int_to_bool(self):
        """Int 0/1 values should become bool."""
        row = pd.Series({
            'symbol': 'AAPL', 'shares': 100.0, 'entry_price': 150.0,
            'current_price': 155.0, 'current_rsi': 45.0,
            'entry_date': pd.Timestamp('2025-06-14'),
            'alpha': 0.12, 'rsi_period': 14, 'rsi_lower': 30, 'rsi_upper': 70,
            'stop_loss_price': 142.5, 'take_profit_price': 172.5,
            'closed': 1, 'exit_date': pd.NaT,
            'exit_price': np.nan, 'realized_return': np.nan,
        })
        result = _df_row_to_dict(row)
        self.assertIs(result['closed'], True)


class TestRunCycleJobsEndpoints(unittest.TestCase):
    """Phase 4: /api/run-cycle returns a job; /api/jobs tracks progress."""

    def setUp(self):
        import threading

        self._orig_password = os.environ.get('DASHBOARD_PASSWORD')
        os.environ['DASHBOARD_PASSWORD'] = 'testpass'

        import jobs as jobs_mod
        # Fresh registry per test so state doesn't leak.
        self.saved_manager = jobs_mod.job_manager
        jobs_mod.job_manager = jobs_mod.JobManager()

        self.shared_state = {
            'last_result': None,
            'cycle_running': False,
            'cycle_flags': {},
            'trigger_event': threading.Event(),
        }
        self.app = create_app(shared_state=self.shared_state)
        self.client = self.app.test_client()

    def tearDown(self):
        if self._orig_password is not None:
            os.environ['DASHBOARD_PASSWORD'] = self._orig_password
        else:
            os.environ.pop('DASHBOARD_PASSWORD', None)
        import jobs as jobs_mod
        jobs_mod.job_manager = self.saved_manager

    @staticmethod
    def _auth_headers():
        import base64
        credentials = base64.b64encode(b'admin:testpass').decode('utf-8')
        return {'Authorization': f'Basic {credentials}'}

    def test_run_cycle_returns_202_with_job_id(self):
        resp = self.client.post('/api/run-cycle', headers=self._auth_headers())
        self.assertEqual(resp.status_code, 202)
        data = resp.get_json()
        self.assertEqual(data['status'], 'queued')
        self.assertTrue(data['job_id'])
        # Job is registered and visible
        detail = self.client.get(f"/api/jobs/{data['job_id']}",
                                 headers=self._auth_headers())
        self.assertEqual(detail.status_code, 200)
        self.assertEqual(detail.get_json()['status'], 'queued')

    def test_run_cycle_conflict_while_job_active(self):
        first = self.client.post(
            '/api/run-cycle', headers=self._auth_headers())
        self.assertEqual(first.status_code, 202)
        second = self.client.post(
            '/api/run-cycle', headers=self._auth_headers())
        self.assertEqual(second.status_code, 409)

    def test_jobs_listing(self):
        resp = self.client.post('/api/run-cycle', headers=self._auth_headers())
        job_id = resp.get_json()['job_id']
        listing = self.client.get('/api/jobs', headers=self._auth_headers())
        self.assertEqual(listing.status_code, 200)
        jobs = listing.get_json()['jobs']
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]['job_id'], job_id)

    def test_job_detail_not_found(self):
        resp = self.client.get('/api/jobs/doesnotexist',
                               headers=self._auth_headers())
        self.assertEqual(resp.status_code, 404)

    def test_job_detail_requires_auth(self):
        resp = self.client.get('/api/jobs/someid')
        self.assertEqual(resp.status_code, 401)


class TestStrategyPerformanceEndpoint(unittest.TestCase):
    """Tests for the /api/strategy-performance endpoint (Performance tab)."""

    def setUp(self):
        self._orig_password = os.environ.get('DASHBOARD_PASSWORD')
        os.environ['DASHBOARD_PASSWORD'] = 'testpass'
        self.mock_storage = Mock()
        self.mock_storage.load_strategy_performance.return_value = [
            {
                'snapshot_date': '2026-09-21',
                'strategy_name': 'rsi_mean_reversion',
                'equity': 100000.0, 'allocation_weight': 0.85,
                'budget_notional': 85000.0, 'open_positions': 1,
                'open_market_value': 9000.0, 'unrealized_pnl': 50.0,
                'realized_pnl': 25.0,
            },
            {
                'snapshot_date': '2026-09-22',
                'strategy_name': 'rsi_mean_reversion',
                'equity': 100010.0, 'allocation_weight': 0.85,
                'budget_notional': 85000.0, 'open_positions': 2,
                'open_market_value': 9500.0, 'unrealized_pnl': 80.0,
                'realized_pnl': 25.0,
            },
            {
                'snapshot_date': '2026-09-22',
                'strategy_name': 'leveraged_flow_portfolio',
                'equity': 100010.0, 'allocation_weight': 0.15,
                'budget_notional': 15000.0, 'open_positions': 3,
                'open_market_value': 14000.0, 'unrealized_pnl': 120.0,
                'realized_pnl': -30.0,
            },
        ]
        self.app = create_app(storage_backend=self.mock_storage)
        self.client = self.app.test_client()

    def tearDown(self):
        if self._orig_password is not None:
            os.environ['DASHBOARD_PASSWORD'] = self._orig_password
        else:
            os.environ.pop('DASHBOARD_PASSWORD', None)

    @staticmethod
    def _auth_headers():
        import base64
        credentials = base64.b64encode(b'admin:testpass').decode('utf-8')
        return {'Authorization': f'Basic {credentials}'}

    def test_requires_auth(self):
        resp = self.client.get('/api/strategy-performance')
        self.assertEqual(resp.status_code, 401)

    def test_returns_strategies_with_series(self):
        resp = self.client.get('/api/strategy-performance',
                               headers=self._auth_headers())
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn('strategies', data)
        by_name = {s['strategy_name']: s for s in data['strategies']}
        self.assertIn('rsi_mean_reversion', by_name)
        self.assertIn('leveraged_flow_portfolio', by_name)

        rsi = by_name['rsi_mean_reversion']
        self.assertEqual(rsi['n_days'], 2)
        self.assertEqual(rsi['first_date'], '2026-09-21')
        self.assertEqual(rsi['last_date'], '2026-09-22')
        self.assertEqual(rsi['realized_pnl'], 25.0)
        self.assertEqual(len(rsi['series']), 2)
        # Latest cumulative = realized + latest unrealized
        self.assertAlmostEqual(
            rsi['series'][-1]['cumulative_pnl'], 25.0 + 80.0)

    def test_no_storage_returns_503(self):
        app = create_app(storage_backend=None)
        client = app.test_client()
        resp = client.get('/api/strategy-performance',
                          headers=self._auth_headers())
        self.assertEqual(resp.status_code, 503)


class TestApiRunsEndpoint(unittest.TestCase):
    """Tests for the /api/runs run-history endpoints (Run Activity tab)."""

    def setUp(self):
        self._orig_password = os.environ.get('DASHBOARD_PASSWORD')
        os.environ['DASHBOARD_PASSWORD'] = 'testpass'
        self.mock_storage = Mock()
        self.mock_storage.load_session_metadata.return_value = [
            {
                'timestamp': '20260930_141200',
                'created_at': '2026-09-30T14:12:00+00:00',
                'metadata': {
                    'status': 'success',
                    'dry_run': False,
                    'start_time': '2026-09-30T14:05:00+00:00',
                    'end_time': '2026-09-30T14:12:00+00:00',
                    'backtest_count': 3,
                    'portfolio_value': 10100.0,
                    'results_summary': {
                        'opportunities_found': 4,
                        'orders_placed': 2,
                        'new_positions': 1,
                        'positions_exited': 1,
                        'errors': [],
                        'orders': [
                            {'symbol': 'AAPL', 'action': 'buy', 'shares': 10,
                             'price': 150.0, 'type': 'market',
                             'strategy': 'rsi_mean_reversion',
                             'timestamp': '2026-09-30T14:10:00+00:00'},
                        ],
                    },
                },
            },
            {
                'timestamp': '20260929_141000',
                'created_at': None,
                'metadata': {},  # empty -> safe defaults
            },
            {
                'timestamp': '20260928_140000',
                'created_at': None,
                # legacy/partial row: only flattened trading_* keys
                'metadata': {
                    'trading_orders_placed': 5,
                    'trading_errors': ['oops'],
                    'backtest_count': 1,
                },
            },
        ]
        self.app = create_app(storage_backend=self.mock_storage)
        self.client = self.app.test_client()

    def tearDown(self):
        if self._orig_password is not None:
            os.environ['DASHBOARD_PASSWORD'] = self._orig_password
        else:
            os.environ.pop('DASHBOARD_PASSWORD', None)

    @staticmethod
    def _auth_headers():
        import base64
        credentials = base64.b64encode(b'admin:testpass').decode('utf-8')
        return {'Authorization': f'Basic {credentials}'}

    def test_requires_auth(self):
        resp = self.client.get('/api/runs')
        self.assertEqual(resp.status_code, 401)

    def test_no_storage_returns_503(self):
        app = create_app(storage_backend=None)
        client = app.test_client()
        resp = client.get('/api/runs', headers=self._auth_headers())
        self.assertEqual(resp.status_code, 503)

    def test_list_returns_normalized_runs_without_orders(self):
        resp = self.client.get('/api/runs', headers=self._auth_headers())
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data['count'], 3)
        run = data['runs'][0]
        self.assertEqual(run['timestamp'], '20260930_141200')
        self.assertEqual(run['status'], 'success')
        self.assertEqual(run['backtest_count'], 3)
        self.assertEqual(run['portfolio_value'], 10100.0)
        self.assertEqual(run['order_count'], 1)
        # Orders are omitted from the list payload (fetch detail for them).
        self.assertNotIn('orders', run)
        self.assertEqual(run['summary']['orders_placed'], 2)
        self.assertEqual(run['summary']['opportunities_found'], 4)
        self.assertEqual(run['summary']['positions_exited'], 1)

    def test_duration_derived_from_start_end(self):
        resp = self.client.get('/api/runs', headers=self._auth_headers())
        run = resp.get_json()['runs'][0]
        self.assertAlmostEqual(run['duration'], 420.0)

    def test_list_falls_back_to_flattened_keys(self):
        resp = self.client.get('/api/runs', headers=self._auth_headers())
        runs = {r['timestamp']: r for r in resp.get_json()['runs']}
        legacy = runs['20260928_140000']
        self.assertEqual(legacy['summary']['orders_placed'], 5)
        self.assertEqual(legacy['summary']['errors'], ['oops'])
        # A run with no metadata yields safe defaults, never a crash.
        empty = runs['20260929_141000']
        self.assertIsNone(empty['summary']['orders_placed'])
        self.assertEqual(empty['summary']['errors'], [])

    def test_detail_includes_orders(self):
        resp = self.client.get('/api/runs/20260930_141200',
                               headers=self._auth_headers())
        self.assertEqual(resp.status_code, 200)
        run = resp.get_json()['run']
        self.assertEqual(len(run['orders']), 1)
        self.assertEqual(run['orders'][0]['symbol'], 'AAPL')

    def test_detail_not_found(self):
        self.mock_storage.load_session_metadata.return_value = []
        resp = self.client.get('/api/runs/nope',
                               headers=self._auth_headers())
        self.assertEqual(resp.status_code, 404)

    def test_detail_requires_auth(self):
        resp = self.client.get('/api/runs/20260930_141200')
        self.assertEqual(resp.status_code, 401)

    def test_limit_is_bounded_and_passed_through(self):
        self.client.get('/api/runs?limit=25', headers=self._auth_headers())
        self.assertEqual(
            self.mock_storage.load_session_metadata.call_args.kwargs.get(
                'limit'),
            25)
        self.mock_storage.load_session_metadata.reset_mock()
        # Out-of-range values are clamped, never passed through raw.
        self.client.get('/api/runs?limit=99999', headers=self._auth_headers())
        self.assertEqual(
            self.mock_storage.load_session_metadata.call_args.kwargs.get(
                'limit'),
            500)


if __name__ == '__main__':
    unittest.main()


class TestCheckAuthConstantTime(unittest.TestCase):
    def test_check_auth(self):
        import health_server
        with patch.dict(os.environ, {'DASHBOARD_PASSWORD': 'pw\u00e9'}):  # pragma: allowlist secret
            self.assertTrue(health_server._check_auth('admin', 'pw\u00e9'))
            self.assertFalse(health_server._check_auth('admin', 'bad'))
            self.assertFalse(health_server._check_auth('root', 'pw\u00e9'))
            self.assertFalse(health_server._check_auth(None, None))
        with patch.dict(os.environ, {'DASHBOARD_PASSWORD': ''}):
            self.assertFalse(health_server._check_auth('admin', ''))

    def test_uses_compare_digest(self):
        import health_server
        env = {'DASHBOARD_PASSWORD': 'pw'}  # pragma: allowlist secret
        with patch.dict(os.environ, env), \
                patch.object(health_server.hmac, 'compare_digest',
                             return_value=True) as cd:
            self.assertTrue(health_server._check_auth('admin', 'pw'))
            self.assertEqual(cd.call_count, 2)
