#!/usr/bin/env python3
"""
Unit tests for the data_provider module.
"""
import os
import sys
import unittest
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd

# Add the app directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'app'))

from alpaca.data.enums import Adjustment  # noqa: E402
from alpaca.trading.enums import PositionSide  # noqa: E402
from data_provider import DataProvider  # noqa: E402
from indicators import TechnicalIndicators  # noqa: E402


class TestDataProvider(unittest.TestCase):
    """Test cases for the DataProvider class."""

    def setUp(self):
        """Set up test fixtures."""
        self.mock_config = {
            'api_key': 'test_key',
            'secret_key': 'test_secret',
            'base_url': 'https://paper-api.alpaca.markets'
        }

    @patch('data_provider.globalConfig')
    def test_data_provider_init_with_credentials(self, mock_config):
        """Test DataProvider initialization with valid credentials."""
        mock_config.get_alpaca_config.return_value = self.mock_config

        with patch('data_provider.StockHistoricalDataClient') as mock_historical, \
                patch('data_provider.TradingClient') as mock_trading:

            data_provider = DataProvider()

            self.assertIsNotNone(data_provider.historical_client)
            self.assertIsNotNone(data_provider.trading_client)
            mock_historical.assert_called_once()
            mock_trading.assert_called_once()

    @patch('data_provider.globalConfig')
    def test_data_provider_init_without_credentials(self, mock_config):
        """Test DataProvider initialization without credentials."""
        mock_config.get_alpaca_config.return_value = {
            'api_key': '', 'secret_key': ''}

        with patch('data_provider.logger') as mock_logger:
            data_provider = DataProvider()

            self.assertIsNone(data_provider.historical_client)
            self.assertIsNone(data_provider.trading_client)
            mock_logger.warning.assert_called()

    @patch('data_provider.globalConfig')
    def test_get_historical_data_success(self, mock_config):
        """Test successful historical data retrieval."""
        mock_config.get_alpaca_config.return_value = self.mock_config

        # Mock the Alpaca response
        mock_bar = Mock()
        mock_bar.timestamp = datetime(2025, 6, 14, 10, 30, 0)
        mock_bar.open = 150.0
        mock_bar.high = 152.5
        mock_bar.low = 149.5
        mock_bar.close = 151.0
        mock_bar.volume = 1000000

        mock_response = {'AAPL': [mock_bar]}

        with patch('data_provider.StockHistoricalDataClient') as mock_client_class:
            mock_client = Mock()
            mock_client.get_stock_bars.return_value = mock_response
            mock_client_class.return_value = mock_client

            data_provider = DataProvider()

            end_date = datetime.now()
            start_date = end_date - timedelta(days=30)
            result = data_provider.get_single_stock_bars(
                'AAPL', start_date, end_date)

            self.assertIsInstance(result, pd.DataFrame)
            self.assertEqual(len(result), 1)
            self.assertEqual(result.iloc[0]['close'], 151.0)

    @patch('data_provider.globalConfig')
    def test_get_historical_data_no_client(self, mock_config):
        """Test historical data retrieval when client is None."""
        mock_config.get_alpaca_config.return_value = {
            'api_key': '', 'secret_key': ''}

        data_provider = DataProvider()

        end_date = datetime.now()
        start_date = end_date - timedelta(days=30)
        result = data_provider.get_single_stock_bars(
            'AAPL', start_date, end_date)

        self.assertTrue(result.empty)

    @patch('data_provider.globalConfig')
    def test_get_historical_data_exception(self, mock_config):
        """Test historical data retrieval with exception."""
        mock_config.get_alpaca_config.return_value = self.mock_config

        with patch('data_provider.StockHistoricalDataClient') as mock_client_class:
            mock_client = Mock()
            mock_client.get_stock_bars.side_effect = Exception("API Error")
            mock_client_class.return_value = mock_client

            with patch('data_provider.logger') as mock_logger:
                data_provider = DataProvider()

                end_date = datetime.now()
                start_date = end_date - timedelta(days=30)
                result = data_provider.get_single_stock_bars(
                    'AAPL', start_date, end_date)

                self.assertTrue(result.empty)
                mock_logger.error.assert_called()

    @patch('data_provider.globalConfig')
    def test_get_multiple_stocks_data(self, mock_config):
        """Test getting data for multiple stocks."""
        mock_config.get_alpaca_config.return_value = self.mock_config

        # Mock the Alpaca response for multiple symbols
        mock_bar_aapl = Mock()
        mock_bar_aapl.timestamp = datetime(2025, 6, 14, 10, 30, 0)
        mock_bar_aapl.close = 151.0

        mock_bar_tsla = Mock()
        mock_bar_tsla.timestamp = datetime(2025, 6, 14, 10, 30, 0)
        mock_bar_tsla.close = 250.0

        with patch('data_provider.StockHistoricalDataClient') as mock_client_class:
            mock_client = Mock()
            # Return different responses per call
            mock_client.get_stock_bars.side_effect = [
                {'AAPL': [mock_bar_aapl]},
                {'TSLA': [mock_bar_tsla]},
            ]
            mock_client_class.return_value = mock_client

            data_provider = DataProvider()

            end_date = datetime.now()
            start_date = end_date - timedelta(days=30)
            result_aapl = data_provider.get_single_stock_bars(
                'AAPL', start_date, end_date)
            result_tsla = data_provider.get_single_stock_bars(
                'TSLA', start_date, end_date)

            self.assertIsInstance(result_aapl, pd.DataFrame)
            self.assertIsInstance(result_tsla, pd.DataFrame)
            self.assertEqual(result_aapl.iloc[0]['close'], 151.0)
            self.assertEqual(result_tsla.iloc[0]['close'], 250.0)

    @staticmethod
    def _bar(ts, close):
        bar = Mock()
        bar.timestamp = ts
        bar.open = close
        bar.high = close
        bar.low = close
        bar.close = close
        bar.volume = 100
        return bar

    @patch('data_provider.globalConfig')
    def test_get_single_stock_bars_omits_limit_by_default(self, mock_config):
        """Default requests carry no total limit, so the SDK paginates fully.

        Alpaca's SDK pages internally at 10k bars; the request ``limit`` is the
        *total* bar count. Omitting it is what lets intraday windows exceed
        10k bars, so it must not be present by default.
        """
        mock_config.get_alpaca_config.return_value = self.mock_config

        page = SimpleNamespace(
            data={'AAPL': [self._bar(datetime(2025, 6, 14, 10, 30), 1.0)]})

        with patch('data_provider.StockHistoricalDataClient') as mock_client_class:
            mock_client = Mock()
            mock_client.get_stock_bars.return_value = page
            mock_client_class.return_value = mock_client

            data_provider = DataProvider()
            result = data_provider.get_single_stock_bars(
                'AAPL', datetime(2025, 6, 1), datetime(2025, 6, 30))

            self.assertEqual(len(result), 1)
            request = mock_client.get_stock_bars.call_args[0][0]
            self.assertIsNone(getattr(request, 'limit', None))
            self.assertNotIn('limit', request.to_request_fields())

    @patch('data_provider.globalConfig')
    def test_get_single_stock_bars_forwards_explicit_limit(self, mock_config):
        """An explicit limit is passed through as the total bar cap."""
        mock_config.get_alpaca_config.return_value = self.mock_config

        page = SimpleNamespace(
            data={'AAPL': [self._bar(datetime(2025, 6, 14, 10, 30), 1.0)]})

        with patch('data_provider.StockHistoricalDataClient') as mock_client_class:
            mock_client = Mock()
            mock_client.get_stock_bars.return_value = page
            mock_client_class.return_value = mock_client

            data_provider = DataProvider()
            data_provider.get_single_stock_bars(
                'AAPL', datetime(2025, 6, 1), datetime(2025, 6, 30), limit=500)

            request = mock_client.get_stock_bars.call_args[0][0]
            self.assertEqual(getattr(request, 'limit', None), 500)

    @patch('data_provider.globalConfig')
    def test_get_single_stock_bars_sorts_by_timestamp(self, mock_config):
        """Bars come back chronologically even if the API returns them out of order."""
        mock_config.get_alpaca_config.return_value = self.mock_config

        page = SimpleNamespace(data={'AAPL': [
            self._bar(datetime(2025, 6, 14, 10, 35), 2.0),
            self._bar(datetime(2025, 6, 14, 10, 30), 1.0),
        ]})

        with patch('data_provider.StockHistoricalDataClient') as mock_client_class:
            mock_client = Mock()
            mock_client.get_stock_bars.return_value = page
            mock_client_class.return_value = mock_client

            data_provider = DataProvider()
            result = data_provider.get_single_stock_bars(
                'AAPL', datetime(2025, 6, 1), datetime(2025, 6, 30))

            self.assertEqual(list(result['close']), [1.0, 2.0])

    @patch('data_provider.globalConfig')
    def test_get_single_stock_bars_forwards_adjustment(self, mock_config):
        """The adjustment policy is passed through to the API request."""
        mock_config.get_alpaca_config.return_value = self.mock_config

        page = SimpleNamespace(
            data={'AAPL': [self._bar(datetime(2025, 6, 14, 10, 30), 1.0)]})

        with patch('data_provider.StockHistoricalDataClient') as mock_client_class:
            mock_client = Mock()
            mock_client.get_stock_bars.return_value = page
            mock_client_class.return_value = mock_client

            data_provider = DataProvider()
            data_provider.get_single_stock_bars(
                'AAPL', datetime(2025, 6, 1), datetime(2025, 6, 30),
                timeframe='5m', adjustment=Adjustment.SPLIT)

            request = mock_client.get_stock_bars.call_args[0][0]
            self.assertEqual(request.adjustment, Adjustment.SPLIT)

    @patch('data_provider.globalConfig')
    def test_get_current_price(self, mock_config):
        """Test getting current price for a symbol."""
        mock_config.get_alpaca_config.return_value = self.mock_config

        # Mock the snapshot response
        mock_snapshot = Mock()
        mock_snapshot.latest_trade.price = 151.50
        mock_response = {'AAPL': mock_snapshot}

        with patch('data_provider.StockHistoricalDataClient') as mock_client_class:
            mock_client = Mock()
            mock_client.get_stock_snapshots.return_value = mock_response
            mock_client_class.return_value = mock_client

            data_provider = DataProvider()

            result = data_provider.get_current_price('AAPL')

            self.assertEqual(result, 151.50)

    @patch('data_provider.globalConfig')
    def test_get_current_price_no_data(self, mock_config):
        """Test getting current price when no data is available."""
        mock_config.get_alpaca_config.return_value = self.mock_config

        with patch('data_provider.StockHistoricalDataClient') as mock_client_class:
            mock_client = Mock()
            mock_client.get_stock_snapshots.return_value = {}
            mock_client_class.return_value = mock_client

            data_provider = DataProvider()

            result = data_provider.get_current_price('INVALID')

            self.assertIsNone(result)

    @patch('data_provider.globalConfig')
    def test_get_market_snapshot(self, mock_config):
        """Test getting current snapshot for symbols."""
        mock_config.get_alpaca_config.return_value = self.mock_config

        with patch('data_provider.StockHistoricalDataClient') as mock_client_class:
            mock_client = Mock()
            # get_current_snapshot calls get_stock_snapshot (singular), returns dict
            mock_client.get_stock_snapshot.return_value = {
                'AAPL': {'latest_trade': {'price': 151.50, 'size': 100}}}
            mock_client_class.return_value = mock_client

            data_provider = DataProvider()

            result = data_provider.get_current_snapshot('AAPL')

            self.assertIsInstance(result, dict)
            self.assertIn('price', result)
            self.assertEqual(result['price'], 151.50)

    @patch('data_provider.globalConfig')
    @patch('data_provider.time.sleep')
    def test_get_current_snapshot_uses_quote_midpoint_without_trade(self, _mock_sleep, mock_config):
        """With no recent trade, the quote midpoint stands in as the price."""
        mock_config.get_alpaca_config.return_value = self.mock_config

        with patch('data_provider.StockHistoricalDataClient') as mock_client_class:
            mock_client = Mock()
            mock_client.get_stock_snapshot.return_value = {
                'AAPL': {'latest_quote': {
                    'bid_price': 13.50, 'ask_price': 13.55,
                    'bid_size': 1, 'ask_size': 1}}}
            mock_client_class.return_value = mock_client

            data_provider = DataProvider()
            result = data_provider.get_current_snapshot('AAPL')

        self.assertEqual(result['price'], 13.525)

    @patch('data_provider.globalConfig')
    @patch('data_provider.time.sleep')
    def test_get_current_positions_uses_snapshot_price_fallback(self, _mock_sleep, mock_config):
        """A missing broker current_price is filled from the snapshot price."""
        mock_config.get_alpaca_config.return_value = self.mock_config
        mock_config.PAPER_TRADE = True
        mock_config.API_RATE_LIMIT_DELAY = 0.0

        with patch('data_provider.StockHistoricalDataClient') as mock_hist, \
                patch('data_provider.TradingClient') as mock_trade:
            hist = Mock()
            hist.get_stock_snapshot.return_value = {
                'AAPL': {'latest_trade': {'price': 151.50, 'size': 100}}}
            mock_hist.return_value = hist

            position = Mock()
            position.symbol = 'AAPL'
            position.qty = 10
            position.side = 'long'
            position.market_value = 0
            position.avg_entry_price = 150.0
            position.unrealized_pl = 0
            position.unrealized_plpc = 0
            position.current_price = 0

            trade = Mock()
            trade.get_all_positions.return_value = [position]
            mock_trade.return_value = trade

            data_provider = DataProvider()
            df = data_provider.get_current_positions_df()

        self.assertEqual(len(df), 1)
        self.assertEqual(df.iloc[0]['current_price'], 151.50)

    @patch('data_provider.globalConfig')
    @patch('data_provider.time.sleep')
    def test_short_positions_are_negative_for_enum_sides(
            self, _mock_sleep, mock_config):
        """The SDK returns a PositionSide enum, whose str() is not 'short'."""
        mock_config.get_alpaca_config.return_value = self.mock_config
        mock_config.PAPER_TRADE = True
        mock_config.API_RATE_LIMIT_DELAY = 0.0

        def position(symbol, qty, side):
            return Mock(symbol=symbol, qty=qty, side=side, market_value='1',
                        avg_entry_price='1', unrealized_pl='0',
                        unrealized_plpc='0', current_price='1')

        with patch('data_provider.StockHistoricalDataClient'), \
                patch('data_provider.TradingClient') as mock_trade:
            mock_trade.return_value.get_all_positions.return_value = [
                position('UNSIGNED', '10', PositionSide.SHORT),
                position('SIGNED', '-10', PositionSide.SHORT),
                position('LONG', '10', PositionSide.LONG)]
            df = DataProvider().get_current_positions_df()
        self.assertEqual(dict(zip(df['symbol'], df['qty'])),
                         {'UNSIGNED': -10.0, 'SIGNED': -10.0, 'LONG': 10.0})

    @patch('data_provider.globalConfig')
    @patch('data_provider.time.sleep')
    def test_get_current_positions_raise_on_error(self, _mock_sleep, mock_config):
        """API failures are an empty frame by default but propagate when the
        caller (position reconcile) must tell failure from 'no positions'."""
        mock_config.get_alpaca_config.return_value = self.mock_config
        mock_config.PAPER_TRADE = True
        mock_config.API_RATE_LIMIT_DELAY = 0.0

        with patch('data_provider.StockHistoricalDataClient'), \
                patch('data_provider.TradingClient') as mock_trade:
            trade = Mock()
            trade.get_all_positions.side_effect = RuntimeError("503")
            mock_trade.return_value = trade
            data_provider = DataProvider()
            self.assertTrue(data_provider.get_current_positions_df().empty)
            with self.assertRaises(RuntimeError):
                data_provider.get_current_positions_df(raise_on_error=True)

    @patch('data_provider.globalConfig')
    @patch('data_provider.time.sleep')
    def test_filter_symbols_by_max_volume(self, _mock_sleep, mock_config):
        """Test universe filter excludes symbols above max volume."""
        mock_config.get_alpaca_config.return_value = self.mock_config
        mock_config.PAPER_TRADE = True
        mock_config.API_RATE_LIMIT_DELAY = 0.0
        mock_config.MIN_PRICE = 8.0
        mock_config.MAX_PRICE = 350.0
        mock_config.MIN_VOLUME = 20
        mock_config.MAX_VOLUME = 2000000

        snapshots = {
            'AAPL': {
                'latest_trade': {'price': 150.0},
                'previous_daily_bar': {'volume': 2500000},
            },
            'MSFT': {
                'latest_trade': {'price': 300.0},
                'previous_daily_bar': {'volume': 1000000},
            },
        }

        with patch('data_provider.StockHistoricalDataClient') as mock_historical_class, \
                patch('data_provider.TradingClient') as mock_trading_class:
            mock_historical = Mock()
            mock_historical.get_stock_snapshot.return_value = snapshots
            mock_historical_class.return_value = mock_historical
            mock_trading_class.return_value = Mock()

            data_provider = DataProvider()
            filtered = data_provider._filter_symbols_by_price(['AAPL', 'MSFT'])

            self.assertEqual(filtered, ['MSFT'])

    @patch('data_provider.globalConfig')
    @patch('data_provider.time.sleep')
    def test_filter_symbols_by_min_dollar_volume(self, _mock_sleep, mock_config):
        """Symbols whose price x previous-day volume is below the floor are dropped."""
        mock_config.get_alpaca_config.return_value = self.mock_config
        mock_config.PAPER_TRADE = True
        mock_config.API_RATE_LIMIT_DELAY = 0.0
        mock_config.MIN_PRICE = 8.0
        mock_config.MAX_PRICE = 1000.0
        mock_config.MIN_VOLUME = 0
        mock_config.MAX_VOLUME = None
        mock_config.MIN_DOLLAR_VOLUME = 20_000_000

        snapshots = {
            # 150 * 200k = 30M  -> passes
            'AAPL': {'latest_trade': {'price': 150.0},
                     'previous_daily_bar': {'volume': 200_000}},
            # 20 * 900k = 18M -> below the floor despite higher share volume
            'CHEAP': {'latest_trade': {'price': 20.0},
                      'previous_daily_bar': {'volume': 900_000}},
            # exactly at the floor -> passes
            'EDGE': {'latest_trade': {'price': 100.0},
                     'previous_daily_bar': {'volume': 200_000}},
        }

        with patch('data_provider.StockHistoricalDataClient') as mock_historical_class, \
                patch('data_provider.TradingClient') as mock_trading_class:
            mock_historical = Mock()
            mock_historical.get_stock_snapshot.return_value = snapshots
            mock_historical_class.return_value = mock_historical
            mock_trading_class.return_value = Mock()

            data_provider = DataProvider()
            filtered = data_provider._filter_symbols_by_price(
                ['AAPL', 'CHEAP', 'EDGE'])

            self.assertEqual(filtered, ['AAPL', 'EDGE'])

    @patch('data_provider.globalConfig')
    @patch('data_provider.time.sleep')
    def test_get_stock_universe_applies_asset_filters(self, _mock_sleep, mock_config):
        """Margin cap, options requirement and leveraged-ETF exclusion use the
        Alpaca asset record (raw and typed assets expose the same fields)."""
        mock_config.get_alpaca_config.return_value = self.mock_config
        mock_config.PAPER_TRADE = True
        mock_config.API_RATE_LIMIT_DELAY = 0.0
        mock_config.MIN_PRICE = 8.0
        mock_config.MAX_PRICE = 1000.0
        mock_config.MIN_VOLUME = 0
        mock_config.MAX_VOLUME = None
        mock_config.MIN_DOLLAR_VOLUME = None
        mock_config.MAX_MARGIN_REQUIREMENT = 30
        mock_config.REQUIRE_OPTIONS = True
        mock_config.EXCLUDE_LEVERAGED_ETFS = True

        def asset(symbol, name, margin=30, attrs=('has_options',)):
            return SimpleNamespace(
                symbol=symbol, name=name, exchange='NASDAQ', tradable=True,
                status='active', maintenance_margin_requirement=margin,
                attributes=list(attrs))

        assets = [
            asset('AAPL', 'Apple Inc. Common Stock'),
            asset('SPY', 'State Street SPDR S&P 500 ETF Trust'),
            asset('TQQQ', 'ProShares UltraPro QQQ', margin=75),
            asset('GME', 'GameStop Corp.', margin=100),
            asset('TSLL', 'Direxion Daily TSLA Bull 2X Shares'),  # margin 30
            asset('SH', 'ProShares Short S&P500'),
            asset('NOOPT', 'No Options Corp.', attrs=()),
            asset('BBW', 'Build-A-Bear Workshop, Inc.'),
            asset('VGSH', 'Vanguard Short-Term Treasury ETF'),
            asset('NOMARGIN', 'Missing Margin Inc.', margin=None),
        ]
        snapshot = {'latest_trade': {'price': 50.0},
                    'previous_daily_bar': {'volume': 1_000_000}}

        with patch('data_provider.StockHistoricalDataClient') as mock_hist_cls, \
                patch('data_provider.TradingClient') as mock_trading_cls:
            mock_historical = Mock()
            mock_historical.get_stock_snapshot.return_value = {
                a.symbol: snapshot for a in assets}
            mock_hist_cls.return_value = mock_historical
            mock_client = Mock()
            mock_client.get_all_assets.return_value = assets
            mock_trading_cls.return_value = mock_client

            df = DataProvider().get_stock_universe()

            self.assertEqual(sorted(df['symbol']), ['AAPL', 'BBW', 'SPY', 'VGSH'])

    def test_is_leveraged_or_inverse_fund(self):
        """Name heuristic flags leveraged/inverse funds but not operating
        companies or plain short-duration bond funds."""
        from data_provider import is_leveraged_or_inverse_fund
        leveraged = [
            'ProShares UltraPro QQQ',
            'Direxion Daily Semiconductor Bull 3X ETF',
            'GraniteShares ETF Trust GraniteShares 2x Long NVDA Daily ETF',
            'ProShares Short S&P500',
            'MicroSectors Travel -3x Inverse Leveraged ETN',
            'ProShares Ultra S&P500',
        ]
        plain = [
            'State Street SPDR S&P 500 ETF Trust',
            'Invesco QQQ Trust, Series 1',
            'Vanguard Short-Term Treasury ETF',
            'Build-A-Bear Workshop, Inc.',
            'Ultra Clean Holdings, Inc. Common Stock',
            'Daily Journal Corp. (S.C.) Common Stock',
            None,
        ]
        for name in leveraged:
            self.assertTrue(is_leveraged_or_inverse_fund(name), name)
        for name in plain:
            self.assertFalse(is_leveraged_or_inverse_fund(name), name)

    @patch('data_provider.globalConfig')
    @patch('data_provider.time.sleep')
    def test_get_stock_universe_falls_back_to_raw_assets(self, _mock_sleep,
                                                         mock_config):
        """Typed assets fetch failing (unknown exchange enum, e.g. TXSE)
        must not empty the universe — the raw JSON fallback engages."""
        mock_config.get_alpaca_config.return_value = self.mock_config
        mock_config.PAPER_TRADE = True
        mock_config.API_RATE_LIMIT_DELAY = 0.0
        mock_config.MIN_PRICE = 8.0
        mock_config.MAX_PRICE = 350.0
        mock_config.MIN_VOLUME = 0
        mock_config.MAX_VOLUME = None

        raw_assets = [
            {'symbol': 'AAPL', 'name': 'Apple', 'exchange': 'NASDAQ',
             'tradable': True, 'status': 'active'},
            {'symbol': 'TXSE1', 'name': 'Texas Listing', 'exchange': 'TXSE',
             'tradable': True, 'status': 'active'},
        ]

        with patch('data_provider.StockHistoricalDataClient') as mock_hist_cls, \
                patch('data_provider.TradingClient') as mock_trading_cls:
            mock_historical = Mock()
            mock_historical.get_stock_snapshot.return_value = {
                'AAPL': {
                    'latest_trade': {'price': 150.0},
                    'previous_daily_bar': {'volume': 1_000_000},
                },
                'TXSE1': {
                    'latest_trade': {'price': 25.0},
                    'previous_daily_bar': {'volume': 1_000_000},
                },
            }
            mock_hist_cls.return_value = mock_historical

            mock_client = Mock()
            # Typed path fails the way the SDK does on an unknown exchange.
            mock_client.get_all_assets.side_effect = ValueError(
                "simulated AssetExchange validation failure")
            # Raw fallback returns plain dicts.
            mock_client.get.return_value = raw_assets
            mock_trading_cls.return_value = mock_client

            data_provider = DataProvider()
            df = data_provider.get_stock_universe()

            mock_client.get.assert_called_once()
            symbols = set(df['symbol'])
            self.assertIn('AAPL', symbols)

    @patch('data_provider.globalConfig')
    @patch('data_provider.time.sleep')
    def test_get_stock_universe_uses_typed_assets_when_available(
            self, _mock_sleep, mock_config):
        """When the typed fetch works, the raw fallback is not called."""
        mock_config.get_alpaca_config.return_value = self.mock_config
        mock_config.PAPER_TRADE = True
        mock_config.API_RATE_LIMIT_DELAY = 0.0
        mock_config.MIN_PRICE = 8.0
        mock_config.MAX_PRICE = 350.0
        mock_config.MIN_VOLUME = 0
        mock_config.MAX_VOLUME = None

        typed_asset = SimpleNamespace(
            symbol='AAPL', name='Apple', exchange='NASDAQ',
            tradable=True, status='active')

        with patch('data_provider.StockHistoricalDataClient') as mock_hist_cls, \
                patch('data_provider.TradingClient') as mock_trading_cls:
            mock_historical = Mock()
            mock_historical.get_stock_snapshot.return_value = {
                'AAPL': {
                    'latest_trade': {'price': 150.0},
                    'previous_daily_bar': {'volume': 1_000_000},
                },
            }
            mock_hist_cls.return_value = mock_historical

            mock_client = Mock()
            mock_client.get_all_assets.return_value = [typed_asset]
            mock_trading_cls.return_value = mock_client

            data_provider = DataProvider()
            df = data_provider.get_stock_universe()

            mock_client.get.assert_not_called()
            self.assertEqual(list(df['symbol']), ['AAPL'])


class TestDataProviderOrderHistory(unittest.TestCase):
    """Test cases for the DataProvider order history methods."""

    def setUp(self):
        self.mock_config = {
            'api_key': 'test_key',
            'secret_key': 'test_secret',
            'base_url': 'https://paper-api.alpaca.markets'
        }

    def _make_mock_order(self, symbol, side, filled_qty, filled_avg_price,
                         submitted_at, filled_at=None, order_type='market', status='filled'):
        """Helper to create a mock Alpaca order object."""
        order = Mock()
        order.symbol = symbol
        order.side = side
        order.filled_qty = str(filled_qty)
        order.filled_avg_price = str(filled_avg_price)
        order.submitted_at = submitted_at
        order.filled_at = filled_at or submitted_at
        order.type = order_type
        order.status = status
        return order

    @patch('data_provider.globalConfig')
    def test_get_filled_orders_for_symbol_success(self, mock_config):
        """Test successfully retrieving filled orders for a symbol."""
        mock_config.get_alpaca_config.return_value = self.mock_config

        with patch('data_provider.TradingClient') as mock_trading_class:
            mock_trading = Mock()
            now = datetime.now()
            mock_trading.get_orders.return_value = [
                self._make_mock_order(
                    'AAPL', 'buy', 10, 150.25,
                    now - timedelta(days=5)
                ),
                self._make_mock_order(
                    'AAPL', 'sell', 5, 155.00,
                    now - timedelta(days=2)
                ),
            ]
            mock_trading_class.return_value = mock_trading

            data_provider = DataProvider()
            result = data_provider.get_filled_orders_for_symbol('AAPL')

            self.assertIsInstance(result, pd.DataFrame)
            self.assertEqual(len(result), 2)
            self.assertIn('symbol', result.columns)
            self.assertIn('side', result.columns)
            self.assertIn('filled_qty', result.columns)
            self.assertIn('filled_avg_price', result.columns)
            self.assertIn('submitted_at', result.columns)
            self.assertEqual(result.iloc[0]['symbol'], 'AAPL')
            self.assertEqual(result.iloc[0]['side'], 'buy')
            self.assertEqual(result.iloc[0]['filled_qty'], 10.0)

            mock_trading.get_orders.assert_called_once()
            # Verify the filter was constructed correctly
            from alpaca.trading.requests import GetOrdersRequest
            call_kwargs = mock_trading.get_orders.call_args.kwargs
            self.assertIn('filter', call_kwargs)
            filter_req = call_kwargs['filter']
            self.assertIsInstance(filter_req, GetOrdersRequest)
            self.assertEqual(filter_req.status, 'closed')
            self.assertEqual(filter_req.symbols, ['AAPL'])
            self.assertEqual(filter_req.limit, 50)
            self.assertEqual(filter_req.direction, 'desc')

    @patch('data_provider.globalConfig')
    def test_get_filled_orders_for_symbol_empty(self, mock_config):
        """Test retrieving filled orders when none exist."""
        mock_config.get_alpaca_config.return_value = self.mock_config

        with patch('data_provider.TradingClient') as mock_trading_class:
            mock_trading = Mock()
            mock_trading.get_orders.return_value = []
            mock_trading_class.return_value = mock_trading

            data_provider = DataProvider()
            result = data_provider.get_filled_orders_for_symbol('UNKNOWN')

            self.assertIsInstance(result, pd.DataFrame)
            self.assertTrue(result.empty)

    @patch('data_provider.globalConfig')
    def test_get_filled_orders_for_symbol_no_client(self, mock_config):
        """Test retrieving filled orders when trading client is None."""
        mock_config.get_alpaca_config.return_value = {
            'api_key': '', 'secret_key': ''}

        data_provider = DataProvider()
        result = data_provider.get_filled_orders_for_symbol('AAPL')

        self.assertIsInstance(result, pd.DataFrame)
        self.assertTrue(result.empty)

    @patch('data_provider.globalConfig')
    def test_get_filled_orders_for_symbol_normalizes_enum_side(self, mock_config):
        """Enum-valued side/type/status must be normalized to lowercase strings."""
        mock_config.get_alpaca_config.return_value = self.mock_config

        class _FakeEnum:
            value = "BUY"

        order = Mock()
        order.symbol = "AAPL"
        order.side = _FakeEnum
        order.filled_qty = "10"
        order.filled_avg_price = "150.25"
        order.submitted_at = datetime.now()
        order.filled_at = datetime.now()
        order.type = _FakeEnum
        order.status = _FakeEnum

        with patch('data_provider.TradingClient') as mock_trading_class:
            mock_trading = Mock()
            mock_trading.get_orders.return_value = [order]
            mock_trading_class.return_value = mock_trading

            data_provider = DataProvider()
            result = data_provider.get_filled_orders_for_symbol('AAPL')

        self.assertEqual(result.iloc[0]['side'], "buy")
        self.assertEqual(result.iloc[0]['order_type'], "buy")
        self.assertEqual(result.iloc[0]['status'], "buy")

    @patch('data_provider.globalConfig')
    def test_get_filled_orders_exposes_order_ids(self, mock_config):
        """Filled orders must expose order_id and client_order_id columns."""
        mock_config.get_alpaca_config.return_value = self.mock_config

        order = Mock()
        order.symbol = "AAPL"
        order.side = "buy"
        order.filled_qty = "10"
        order.filled_avg_price = "150.25"
        order.submitted_at = datetime.now()
        order.filled_at = datetime.now()
        order.type = "market"
        order.status = "filled"
        order.id = "order_123"
        order.client_order_id = "AAPL-BUY-1"

        with patch('data_provider.TradingClient') as mock_trading_class:
            mock_trading = Mock()
            mock_trading.get_orders.return_value = [order]
            mock_trading_class.return_value = mock_trading

            data_provider = DataProvider()
            result = data_provider.get_filled_orders_for_symbol('AAPL')

        self.assertEqual(result.iloc[0]['order_id'], "order_123")
        self.assertEqual(result.iloc[0]['client_order_id'], "AAPL-BUY-1")

    @patch('data_provider.globalConfig')
    def test_get_entry_order_info_includes_order_ids(self, mock_config):
        """The entry lookup also returns the order ids (strategy-tagged)."""
        mock_config.get_alpaca_config.return_value = self.mock_config
        order = self._make_mock_order(
            'VSH', 'buy', 11, 26.33, datetime(2026, 12, 21, 14, 39, 14))
        order.id = "o-vsh"
        order.client_order_id = "MR_VSH-BUY-20261221093914868000"

        with patch('data_provider.TradingClient') as mock_trading_class:
            mock_trading = Mock()
            mock_trading.get_orders.return_value = [order]
            mock_trading_class.return_value = mock_trading
            dp = DataProvider()
            info = dp.get_entry_order_info('VSH', side='long')
            legacy = dp.get_entry_order_for_symbol('VSH', side='long')

        self.assertEqual(info['client_order_id'],
                         "MR_VSH-BUY-20261221093914868000")
        self.assertEqual(info['order_id'], "o-vsh")
        self.assertEqual(info['filled_avg_price'], 26.33)
        self.assertEqual(legacy, (info['submitted_at'], 26.33))

    @patch('data_provider.globalConfig')
    def test_filled_client_order_ids_since(self, mock_config):
        mock_config.get_alpaca_config.return_value = self.mock_config
        filled = Mock(filled_qty="11", client_order_id="MR_VSH-BUY-1")
        partial = Mock(filled_qty="2", client_order_id="MR_KIM-BUY-1")
        unfilled = Mock(filled_qty="0", client_order_id="MR_STM-BUY-1")

        with patch('data_provider.TradingClient') as mock_trading_class:
            mock_trading = Mock()
            mock_trading.get_orders.return_value = [filled, partial, unfilled]
            mock_trading_class.return_value = mock_trading
            dp = DataProvider()
            ids = dp.get_filled_client_order_ids_since(datetime(2026, 12, 21))
            mock_trading.get_orders.side_effect = RuntimeError("down")
            failed = dp.get_filled_client_order_ids_since(datetime(2026, 12, 21))

        self.assertEqual(ids, ["MR_VSH-BUY-1", "MR_KIM-BUY-1"])
        self.assertIsNone(failed)

    @patch('data_provider.globalConfig')
    def test_get_entry_order_for_symbol_long(self, mock_config):
        """Test finding entry order for a long position."""
        mock_config.get_alpaca_config.return_value = self.mock_config

        with patch('data_provider.TradingClient') as mock_trading_class:
            mock_trading = Mock()
            now = datetime(2026, 5, 15, 10, 30, 0)
            mock_trading.get_orders.return_value = [
                self._make_mock_order(
                    'AAPL', 'sell', 10, 165.00,
                    now - timedelta(days=1)
                ),
                self._make_mock_order(
                    'AAPL', 'buy', 10, 150.25,
                    now - timedelta(days=10)
                ),
            ]
            mock_trading_class.return_value = mock_trading

            data_provider = DataProvider()
            result = data_provider.get_entry_order_for_symbol(
                'AAPL', side='long')

            self.assertIsNotNone(result)
            submitted_at, price = result
            self.assertIsInstance(submitted_at, datetime)
            self.assertEqual(price, 150.25)

    @patch('data_provider.globalConfig')
    def test_get_entry_order_for_symbol_short(self, mock_config):
        """Test finding entry order for a short position."""
        mock_config.get_alpaca_config.return_value = self.mock_config

        with patch('data_provider.TradingClient') as mock_trading_class:
            mock_trading = Mock()
            now = datetime(2026, 5, 15, 10, 30, 0)
            mock_trading.get_orders.return_value = [
                self._make_mock_order(
                    'TSLA', 'buy', 5, 200.00,
                    now - timedelta(days=3)
                ),
                self._make_mock_order(
                    'TSLA', 'sell', 5, 210.00,
                    now - timedelta(days=8)
                ),
            ]
            mock_trading_class.return_value = mock_trading

            data_provider = DataProvider()
            result = data_provider.get_entry_order_for_symbol(
                'TSLA', side='short')

            self.assertIsNotNone(result)
            submitted_at, price = result
            self.assertIsInstance(submitted_at, datetime)
            self.assertEqual(price, 210.00)

    @patch('data_provider.globalConfig')
    def test_get_entry_order_for_symbol_no_match(self, mock_config):
        """Test finding entry order when no matching order exists."""
        mock_config.get_alpaca_config.return_value = self.mock_config

        with patch('data_provider.TradingClient') as mock_trading_class:
            mock_trading = Mock()
            mock_trading.get_orders.return_value = []
            mock_trading_class.return_value = mock_trading

            data_provider = DataProvider()
            result = data_provider.get_entry_order_for_symbol(
                'NONE', side='long')

            self.assertIsNone(result)

    @patch('data_provider.globalConfig')
    def test_get_entry_order_for_symbol_returns_buy_not_sell(self, mock_config):
        """Test long entry ignores sell orders."""
        mock_config.get_alpaca_config.return_value = self.mock_config

        with patch('data_provider.TradingClient') as mock_trading_class:
            mock_trading = Mock()
            now = datetime(2026, 5, 15, 10, 30, 0)
            mock_trading.get_orders.return_value = [
                self._make_mock_order(
                    'AAPL', 'sell', 10, 155.00,
                    now - timedelta(days=1)
                ),
            ]
            mock_trading_class.return_value = mock_trading

            data_provider = DataProvider()
            result = data_provider.get_entry_order_for_symbol(
                'AAPL', side='long')

            self.assertIsNone(result)


class TestTechnicalIndicators(unittest.TestCase):
    """Test cases for the TechnicalIndicators class."""

    def test_calculate_rsi(self):
        """Test RSI calculation."""
        # Create sample price data
        prices = pd.Series([100, 105, 103, 108, 110, 107,
                           112, 115, 113, 118, 120, 117, 122, 125, 123])

        rsi = TechnicalIndicators.calculate_rsi(prices, period=14)

        self.assertIsInstance(rsi, pd.Series)
        self.assertEqual(len(rsi), len(prices))
        # RSI should be between 0 and 100
        valid_rsi = rsi.dropna()
        self.assertTrue(all(0 <= val <= 100 for val in valid_rsi))

    def test_calculate_rsi_pure_uptrend_is_100(self):
        df = pd.DataFrame({'close': [float(100 + i) for i in range(30)]})
        rsi = TechnicalIndicators.calculate_rsi(df, period=14)
        self.assertEqual(rsi.iloc[-1], 100.0)
        self.assertEqual(rsi.iloc[5], 100.0)
        self.assertEqual(rsi.iloc[0], 50.0)  # warmup: no change yet

    def test_calculate_rsi_flat_is_50_and_pure_downtrend_is_0(self):
        flat = pd.DataFrame({'close': [100.0] * 30})
        self.assertTrue((TechnicalIndicators.calculate_rsi(flat, 14) == 50).all())
        down = pd.DataFrame({'close': [float(200 - i) for i in range(30)]})
        self.assertAlmostEqual(TechnicalIndicators.calculate_rsi(down, 14).iloc[-1], 0.0)

    def test_calculate_rsi_insufficient_data(self):
        """Test RSI calculation with insufficient data."""
        prices = pd.Series([100, 105, 103])  # Only 3 data points

        rsi = TechnicalIndicators.calculate_rsi(prices, period=14)

        # Should return NaN for insufficient data
        self.assertTrue(rsi.isna().all())

    def test_calculate_moving_average(self):
        """Test moving average calculation."""
        prices = pd.Series([10, 12, 14, 16, 18, 20, 22, 24, 26, 28])

        ma = TechnicalIndicators.calculate_moving_average(prices, window=5)

        self.assertIsInstance(ma, pd.Series)
        self.assertEqual(len(ma), len(prices))

        # Check that the 5th value is the average of first 5 values
        expected_5th = (10 + 12 + 14 + 16 + 18) / 5
        self.assertAlmostEqual(ma.iloc[4], expected_5th)

    def test_calculate_bollinger_bands(self):
        """Test Bollinger Bands calculation."""
        prices = pd.Series([100, 102, 104, 103, 105, 107,
                           106, 108, 110, 109, 111, 113, 112, 114, 116])

        upper, middle, lower = TechnicalIndicators.calculate_bollinger_bands(
            prices, window=10, num_std=2)

        self.assertIsInstance(upper, pd.Series)
        self.assertIsInstance(middle, pd.Series)
        self.assertIsInstance(lower, pd.Series)

        # Upper band should be above middle, middle above lower
        valid_data = ~(upper.isna() | middle.isna() | lower.isna())
        if valid_data.any():
            self.assertTrue(all(upper[valid_data] >= middle[valid_data]))
            self.assertTrue(all(middle[valid_data] >= lower[valid_data]))

    def test_calculate_macd(self):
        """Test MACD calculation."""
        prices = pd.Series(range(100, 150))  # Trending upward

        macd_line, signal_line, histogram = TechnicalIndicators.calculate_macd(
            prices)

        self.assertIsInstance(macd_line, pd.Series)
        self.assertIsInstance(signal_line, pd.Series)
        self.assertIsInstance(histogram, pd.Series)
        self.assertEqual(len(macd_line), len(prices))

    def test_calculate_stochastic(self):
        """Test Stochastic oscillator calculation."""
        high = pd.Series([105, 107, 109, 108, 110, 112, 111, 113, 115, 114])
        low = pd.Series([95, 97, 99, 98, 100, 102, 101, 103, 105, 104])
        close = pd.Series([100, 102, 104, 103, 105, 107, 106, 108, 110, 109])

        k_percent, d_percent = TechnicalIndicators.calculate_stochastic(
            high, low, close)

        self.assertIsInstance(k_percent, pd.Series)
        self.assertIsInstance(d_percent, pd.Series)

        # Stochastic should be between 0 and 100
        valid_k = k_percent.dropna()
        valid_d = d_percent.dropna()
        if len(valid_k) > 0:
            self.assertTrue(all(0 <= val <= 100 for val in valid_k))
        if len(valid_d) > 0:
            self.assertTrue(all(0 <= val <= 100 for val in valid_d))


if __name__ == '__main__':
    unittest.main()
