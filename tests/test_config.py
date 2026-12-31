#!/usr/bin/env python3
"""
Unit tests for the Config class.
"""
import os
import sys
import unittest
from unittest.mock import mock_open, patch

# Add the app directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'app'))


class TestConfig(unittest.TestCase):
    """Test cases for the Config class."""

    def setUp(self):
        """Set up test fixtures."""
        # Clear any existing environment variables *for this test only*.
        # `patch.dict` snapshots os.environ and restores it on cleanup; the
        # previous bare `del os.environ[...]` permanently removed the
        # credentials that tests/conftest-loaded `.env` provides, which made
        # the live integration tests skip themselves for the rest of the run.
        self._env_patcher = patch.dict(os.environ)
        self._env_patcher.start()
        self.addCleanup(self._env_patcher.stop)

        env_vars_to_clear = [
            'ENVIRONMENT', 'ALPACA_DEV_PAPER_KEY', 'ALPACA_DEV_PAPER_SECRET',
            'ALPACA_QA_PAPER_KEY', 'ALPACA_QA_PAPER_SECRET',
            'ALPACA_LIVE_KEY', 'ALPACA_LIVE_SECRET'
        ]
        for var in env_vars_to_clear:
            os.environ.pop(var, None)

    @patch('config.load_dotenv')
    @patch.dict(os.environ, {
        'ENVIRONMENT': 'dev',
        'ALPACA_DEV_PAPER_KEY': 'test_key',
        'ALPACA_DEV_PAPER_SECRET': 'test_secret',
    })
    @patch('builtins.open', mock_open(read_data='{"BACKTEST_START_DAYS": 365}'))
    def test_config_init_dev_environment(self, _mock_dotenv):
        """Test Config initialization in dev environment."""
        from config import Config

        test_config = Config()

        self.assertEqual(test_config.ENVIRONMENT, 'dev')

    @patch('config.load_dotenv')
    @patch.dict(os.environ, {'ENVIRONMENT': 'invalid'})
    @patch('builtins.open', mock_open(read_data='{"BACKTEST_START_DAYS": 365}'))
    @patch('builtins.print')
    def test_config_invalid_environment(self, mock_print, _mock_dotenv):
        """Test Config with invalid environment setting."""
        from config import Config

        test_config = Config()

        # Should default to 'dev'
        self.assertEqual(test_config.ENVIRONMENT, 'dev')
        mock_print.assert_called()

    @patch('config.load_dotenv')
    @patch.dict(os.environ, {})
    @patch('builtins.open', mock_open(read_data='{"BACKTEST_START_DAYS": 365}'))
    def test_config_missing_required_vars(self, _mock_dotenv):
        """Test Config with missing required environment variables."""
        from config import Config

        # Note: Config doesn't raise ValueError for missing vars, just logs warnings
        test_config = Config()

        # The config should still initialize with defaults
        self.assertEqual(test_config.ENVIRONMENT, 'dev')

    @patch('config.load_dotenv')
    @patch.dict(os.environ, {
        'ENVIRONMENT': 'qa',
        'ALPACA_QA_PAPER_KEY': 'qa_key',
        'ALPACA_QA_PAPER_SECRET': 'qa_secret',
    })
    @patch('builtins.open', mock_open(read_data='{"BACKTEST_START_DAYS": 180}'))
    def test_config_qa_environment(self, _mock_dotenv):
        """Test Config initialization in QA environment."""
        from config import Config

        test_config = Config()

        self.assertEqual(test_config.ENVIRONMENT, 'qa')

    @patch('config.load_dotenv')
    @patch.dict(os.environ, {
        'ENVIRONMENT': 'prod',
        'ALPACA_LIVE_KEY': 'live_key',
        'ALPACA_LIVE_SECRET': 'live_secret',
    })
    @patch('builtins.open', mock_open(read_data='{"BACKTEST_START_DAYS": 730}'))
    def test_config_prod_environment(self, _mock_dotenv):
        """Test Config initialization in prod environment."""
        from config import Config

        test_config = Config()

        self.assertEqual(test_config.ENVIRONMENT, 'prod')

    @patch('config.load_dotenv')
    @patch.dict(os.environ, {
        'ENVIRONMENT': 'dev',
        'ALPACA_DEV_PAPER_KEY': 'test_key',
        'ALPACA_DEV_PAPER_SECRET': 'test_secret',
    })
    @patch('builtins.open', side_effect=FileNotFoundError())
    def test_config_missing_json_file(self, _mock_open_file, _mock_dotenv):
        """Test Config with missing JSON configuration file."""
        from config import Config

        # Config doesn't raise FileNotFoundError, it uses defaults
        test_config = Config()
        self.assertEqual(test_config.ENVIRONMENT, 'dev')

    @patch('config.load_dotenv')
    @patch.dict(os.environ, {
        'ENVIRONMENT': 'dev',
        'ALPACA_DEV_PAPER_KEY': 'test_key',
        'ALPACA_DEV_PAPER_SECRET': 'test_secret',
    })
    @patch('builtins.open', mock_open(read_data='invalid json'))
    def test_config_invalid_json(self, _mock_dotenv):
        """Test Config with invalid JSON configuration."""
        from config import Config

        # Config doesn't raise JSONDecodeError, it uses defaults
        test_config = Config()
        self.assertEqual(test_config.ENVIRONMENT, 'dev')

    @patch('config.load_dotenv')
    @patch.dict(os.environ, {
        'ENVIRONMENT': 'dev',
        'ALPACA_DEV_PAPER_KEY': 'test_key',
        'ALPACA_DEV_PAPER_SECRET': 'test_secret',
    })
    @patch('builtins.open', mock_open(read_data='{"BACKTEST_START_DAYS": 365, "MAX_PORTFOLIO_VALUE": 100000}'))
    def test_get_alpaca_config_dev(self, _mock_dotenv):
        """Test getting Alpaca configuration for dev environment."""
        from config import Config

        test_config = Config()
        alpaca_config = test_config.get_alpaca_config()

        self.assertEqual(alpaca_config['api_key'], 'test_key')
        self.assertEqual(alpaca_config['secret_key'], 'test_secret')
        self.assertEqual(alpaca_config['base_url'],
                         'https://paper-api.alpaca.markets')

    @patch('config.load_dotenv')
    @patch.dict(os.environ, {
        'ENVIRONMENT': 'prod',
        'ALPACA_LIVE_KEY': 'live_key',
        'ALPACA_LIVE_SECRET': 'live_secret',
        'ALPACA_QA_PAPER_KEY': 'qa_key',
        'ALPACA_QA_PAPER_SECRET': 'qa_secret'
    })
    @patch('builtins.open', mock_open(read_data='{"trading": {"paper_trade": false}}'))
    def test_get_alpaca_config_prod(self, _mock_dotenv):
        """Test getting Alpaca configuration for prod environment with live trading."""
        from config import Config

        test_config = Config()
        alpaca_config = test_config.get_alpaca_config()

        self.assertEqual(alpaca_config['api_key'], 'live_key')
        self.assertEqual(alpaca_config['secret_key'], 'live_secret')
        self.assertEqual(alpaca_config['base_url'],
                         'https://api.alpaca.markets')

    @patch('config.load_dotenv')
    @patch.dict(os.environ, {
        'ENVIRONMENT': 'prod',
        'ALPACA_LIVE_KEY': 'live_key',
        'ALPACA_LIVE_SECRET': 'live_secret',
        'ALPACA_QA_PAPER_KEY': 'qa_paper_key',
        'ALPACA_QA_PAPER_SECRET': 'qa_paper_secret'
    })
    @patch('builtins.open', mock_open(read_data='{"trading": {"paper_trade": true}}'))
    def test_get_alpaca_config_prod_paper(self, _mock_dotenv):
        """Test getting Alpaca configuration for prod environment with paper trading."""
        from config import Config

        test_config = Config()
        alpaca_config = test_config.get_alpaca_config()

        self.assertEqual(alpaca_config['api_key'], 'qa_paper_key')
        self.assertEqual(alpaca_config['secret_key'], 'qa_paper_secret')
        self.assertEqual(alpaca_config['base_url'],
                         'https://paper-api.alpaca.markets')

    @patch('config.load_dotenv')
    @patch.dict(os.environ, {
        'ENVIRONMENT': 'dev',
        'ALPACA_DEV_PAPER_KEY': 'test_key',
        'ALPACA_DEV_PAPER_SECRET': 'test_secret',
    })
    @patch('builtins.open', mock_open(read_data=(
        '{"data_filtering": {"min_volume": 1000, "max_volume": 2500000, "min_price": 10.0, '
        '"max_price": 250.0, "min_dollar_volume": 20000000, "max_margin_requirement": 30, '
        '"require_options": true, "exclude_leveraged_etfs": true}}')))
    def test_data_filtering_max_limits_loaded(self, _mock_dotenv):
        """Volume/price limits and the Alpaca-based universe filters load from config."""
        from config import Config

        test_config = Config()

        self.assertEqual(test_config.MIN_VOLUME, 1000)
        self.assertEqual(test_config.MAX_VOLUME, 2500000)
        self.assertEqual(test_config.MIN_PRICE, 10.0)
        self.assertEqual(test_config.MAX_PRICE, 250.0)
        self.assertEqual(test_config.MIN_DOLLAR_VOLUME, 20000000)
        self.assertEqual(test_config.MAX_MARGIN_REQUIREMENT, 30)
        self.assertTrue(test_config.REQUIRE_OPTIONS)
        self.assertTrue(test_config.EXCLUDE_LEVERAGED_ETFS)

    @patch('config.load_dotenv')
    @patch.dict(os.environ, {
        'ENVIRONMENT': 'dev',
        'ALPACA_DEV_PAPER_KEY': 'test_key',
        'ALPACA_DEV_PAPER_SECRET': 'test_secret',
    })
    @patch('builtins.open', mock_open(read_data=(
        '{"data_filtering": {"min_volume": 1000, "min_price": 10.0, "max_price": 250.0}}')))
    def test_data_filtering_max_limits_default_none(self, _mock_dotenv):
        """Optional universe filters default to off when omitted."""
        from config import Config

        test_config = Config()

        self.assertIsNone(test_config.MAX_VOLUME)
        self.assertIsNone(test_config.MIN_DOLLAR_VOLUME)
        self.assertIsNone(test_config.MAX_MARGIN_REQUIREMENT)
        self.assertFalse(test_config.REQUIRE_OPTIONS)
        self.assertFalse(test_config.EXCLUDE_LEVERAGED_ETFS)

    @patch('config.load_dotenv')
    @patch.dict(os.environ, {
        'ENVIRONMENT': 'dev',
        'ALPACA_DEV_PAPER_KEY': 'test_key',
        'ALPACA_DEV_PAPER_SECRET': 'test_secret',
        'DATABASE_URL': 'postgresql://u:p@h/db',
    })
    @patch('builtins.open', mock_open(read_data='{"storage_backend": "postgres"}'))
    def test_storage_backend_from_json_not_clobbered(self, _mock_dotenv):
        """storage_backend from JSON must survive setup_data_parameters."""
        from config import Config

        test_config = Config()

        self.assertEqual(test_config.STORAGE_BACKEND, 'postgres')
        self.assertEqual(test_config.DATABASE_URL, 'postgresql://u:p@h/db')

    @patch('config.load_dotenv')
    @patch.dict(os.environ, {
        'ENVIRONMENT': 'dev',
        'ALPACA_DEV_PAPER_KEY': 'test_key',
        'ALPACA_DEV_PAPER_SECRET': 'test_secret',
    })
    @patch('builtins.open', side_effect=FileNotFoundError())
    def test_storage_backend_defaults_to_postgres_without_json(self, _mock_open_file, _mock_dotenv):
        """storage_backend defaults to postgres when the JSON config is missing."""
        from config import Config

        test_config = Config()

        self.assertEqual(test_config.STORAGE_BACKEND, 'postgres')


if __name__ == '__main__':
    unittest.main()
