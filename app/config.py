"""
Configuration module for the trading algorithm.
Contains all parameters and environment variables.
"""
import json
import os
from datetime import datetime, timedelta
from typing import Any, Dict

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class Config:
    """Configuration class for trading algorithm parameters."""

    def __init__(self):
        self.load_environment_variables()
        self.load_json_config()
        self.setup_data_parameters()

    def load_environment_variables(self):
        """Load API keys and credentials from environment variables."""
        # Alpaca credentials are read directly from environment variables
        # Set these environment variables:
        # - ALPACA_DEV_PAPER_KEY: Your dev paper trading API key
        # - ALPACA_DEV_PAPER_SECRET: Your dev paper trading secret key
        # - ALPACA_QA_PAPER_KEY: Your qa paper trading API key
        # - ALPACA_QA_PAPER_SECRET: Your qa paper trading secret key
        # - ALPACA_LIVE_KEY: Your live trading API key (for prod only)
        # - ALPACA_LIVE_SECRET: Your live trading secret key (for prod only)
        # - ENVIRONMENT: Environment setting (dev, qa, prod) - defaults to 'dev'

        # Environment setting (dev, qa, prod)
        self.ENVIRONMENT = os.getenv('ENVIRONMENT', 'dev').lower()
        if self.ENVIRONMENT not in ['dev', 'qa', 'prod']:
            print(
                f"Warning: Invalid ENVIRONMENT value '{self.ENVIRONMENT}'. Must be 'dev', 'qa', or 'prod'. Defaulting to 'dev'.")
            self.ENVIRONMENT = 'dev'

        # Check for required environment variables based on environment
        if self.ENVIRONMENT == 'dev':
            required_vars = ['ALPACA_DEV_PAPER_KEY', 'ALPACA_DEV_PAPER_SECRET']
        elif self.ENVIRONMENT == 'qa':
            required_vars = ['ALPACA_QA_PAPER_KEY', 'ALPACA_QA_PAPER_SECRET']
        elif self.ENVIRONMENT == 'prod':
            required_vars = ['ALPACA_LIVE_KEY', 'ALPACA_LIVE_SECRET']

        missing_vars = [var for var in required_vars if not os.getenv(var)]

        if missing_vars:
            print(
                f"Warning: Missing required environment variables for {self.ENVIRONMENT} environment: {missing_vars}")
            print("Set these environment variables for the algorithm to work properly.")

        # Optional variables
        # DATABASE_URL: Postgres connection string (required when STORAGE_BACKEND=postgres)
        #   Format: postgresql://user:password@host:port/dbname
        optional_vars = ['DATABASE_URL']
        for var in optional_vars:
            if not os.getenv(var):
                print(f"Info: Optional environment variable {var} not set.")

        # Never print the secret value itself — only whether it is present.
        # (This previously echoed the full key, including the LIVE key in prod.)
        secret_env = (
            'ALPACA_DEV_PAPER_SECRET' if self.ENVIRONMENT == 'dev'
            else 'ALPACA_QA_PAPER_SECRET' if self.ENVIRONMENT == 'qa'
            else 'ALPACA_LIVE_SECRET'
        )
        print(
            f"Info: Running in '{self.ENVIRONMENT}' environment. "
            f"Alpaca secret ({secret_env}): "
            f"{'loaded' if os.getenv(secret_env) else 'Not Set'}")

    def load_json_config(self):
        """Load configuration from environment-specific JSON file."""
        config_dir = os.path.join(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__))), 'config')
        config_file = os.path.join(config_dir, f'{self.ENVIRONMENT}.json')

        try:
            with open(config_file, 'r') as f:
                config_data = json.load(f)

            # Trading parameters
            trading = config_data.get('trading', {})
            self.PAPER_TRADE = trading.get('paper_trade', True)
            self.MAX_POSITIONS = trading.get('max_positions', 10)
            self.MAX_NEW_POSITIONS_PER_DAY = trading.get(
                'max_new_positions', 2)
            self.POSITION_SIZE_PCT = trading.get('position_size_pct', 0.1)
            self.MIN_CASH_PCT = trading.get('min_cash_pct', 0.1)
            self.STOP_LOSS_PCT = trading.get('stop_loss_pct', 0.05)
            self.TAKE_PROFIT_PCT = trading.get('take_profit_pct', 0.15)
            self.MAX_HOLD_DAYS = trading.get('max_hold_days', 30)
            self.MIN_WIN_RATE = trading.get('min_win_rate', 0.7)
            self.MIN_NUM_TRADES = trading.get('min_num_trades', 3)
            self.ENABLE_SHORT_SELLING = trading.get(
                'enable_short_selling', False)
            self.MAX_SHORT_LONG_RATIO = trading.get(
                'max_short_long_ratio', 0.30)

            # Only submit entry orders during regular trading hours. Off-hours
            # submissions queue at the broker and produce phantom positions
            # recorded at estimated prices.
            self.ENFORCE_RTH_ENTRIES = trading.get(
                'enforce_rth_entries', True)

            # Max seconds to wait for a cancelled, unconfirmed entry order to
            # reach a terminal status. If it still hasn't settled, the order
            # goes on the unsettled-entry watch list (resolved on later ticks).
            self.ENTRY_CANCEL_SETTLE_SECONDS = float(trading.get(
                'entry_cancel_settle_seconds', 30))

            # Max seconds to wait for a market ENTRY to fill before cancelling
            # it. Right after the open Alpaca can take 10s+ just to route an
            # order; 5s cancelled every momentum_rank buy on 2026-11-16.
            self.ENTRY_FILL_WAIT_SECONDS = float(trading.get(
                'entry_fill_wait_seconds', 30))

            # Queue entry signals generated outside regular trading hours and
            # submit them at the next market open instead of dropping them.
            self.QUEUE_OFF_HOURS_ENTRIES = trading.get(
                'queue_off_hours_entries', True)

            # Pending signals expire once more than this many trading
            # sessions have opened since they were queued (see
            # flush_queued_entries).
            self.PENDING_SIGNAL_MAX_AGE_DAYS = trading.get(
                'pending_signal_max_age_days', 1)

            # Queued entries are first submitted this many minutes after the
            # open (Alpaca paper leaves market orders 'new' for 30s+ in the
            # opening minute), and an entry that fails to fill is retried on
            # later ticks until QUEUED_ENTRY_RETRY_MINUTES after the open.
            self.QUEUED_ENTRY_START_DELAY_MINUTES = float(trading.get(
                'queued_entry_start_delay_minutes', 5))
            self.QUEUED_ENTRY_RETRY_MINUTES = float(trading.get(
                'queued_entry_retry_minutes', 60))

            # Portfolio risk controls (new entries only; see app/risk.py).
            self.MAX_DAILY_LOSS_PCT = trading.get('max_daily_loss_pct', 0.03)
            self.MAX_DRAWDOWN_HALT_PCT = trading.get(
                'max_drawdown_halt_pct', 0.15)
            self.TRADING_HALTED = trading.get('halted', False)

            # Intraday forced-exit time (ET) and lead minutes.
            self.INTRADAY_EXIT_TIME = trading.get(
                'intraday_exit_time', '15:55')
            self.INTRADAY_EXIT_LEAD_MINUTES = trading.get(
                'intraday_exit_lead_minutes', 5)

            # Reconcile cancels broker orders whose symbol has no live position
            # (orphan legs) — a resting sell on a flat symbol can open a short.
            self.CANCEL_ORPHAN_ORDERS = trading.get(
                'cancel_orphan_orders', True)

            # Backtesting parameters
            backtesting = config_data.get('backtesting', {})
            self.BACKTEST_INIT_CASH = backtesting.get('init_cash', 10000)
            self.BACKTEST_MONTHS = backtesting.get('months', 6)
            self.N_JOBS = backtesting.get('n_jobs', -1)
            # Execution-cost model for backtests (applied adversely per fill)
            self.BACKTEST_SLIPPAGE_BPS = backtesting.get('slippage_bps', 5)
            self.BACKTEST_COMMISSION_PER_SHARE = backtesting.get(
                'commission_per_share', 0.0)
            self.BACKTEST_SEC_FEE_BPS = backtesting.get('sec_fee_bps', 0.0278)
            self.BACKTEST_START_DATE = datetime.now() - timedelta(days=self.BACKTEST_MONTHS * 30)

            # RSI optimization ranges
            rsi_opt = config_data.get('rsi_optimization', {})
            period_range = rsi_opt.get('period_range', {})
            lower_range = rsi_opt.get('lower_range', {})
            upper_range = rsi_opt.get('upper_range', {})

            # Feature flag: enable/disable two-stage (coarse + fine) optimization
            self.RSI_FINE_TUNING_ENABLED = rsi_opt.get(
                'fine_tuning_enabled', False)

            self.RSI_PERIOD_RANGE = (
                period_range.get('start', 3),
                period_range.get('stop', 34),
                period_range.get('step', 10)
            )

            self.RSI_LOWER_RANGE = (
                lower_range.get('start', 20),
                lower_range.get('stop', 41),
                lower_range.get('step', 5)
            )

            self.RSI_UPPER_RANGE = (
                upper_range.get('start', 60),
                upper_range.get('stop', 85),
                upper_range.get('step', 5)
            )

            # Data filtering parameters
            data_filtering = config_data.get('data_filtering', {})
            self.MIN_VOLUME = data_filtering.get('min_volume', 1000000)
            self.MIN_PRICE = data_filtering.get('min_price', 15.0)
            self.MAX_PRICE = data_filtering.get('max_price', 200.0)
            self.MAX_VOLUME = data_filtering.get('max_volume')
            # Alpaca exposes no market cap, so size/quality is filtered with
            # proxies it does expose. All default to off (None / False).
            # Volume-based thresholds use the account's data feed (IEX on the
            # free plan, a few percent of consolidated volume).
            self.MIN_DOLLAR_VOLUME = data_filtering.get('min_dollar_volume')
            self.MAX_MARGIN_REQUIREMENT = data_filtering.get(
                'max_margin_requirement')
            self.REQUIRE_OPTIONS = data_filtering.get('require_options', False)
            self.EXCLUDE_LEVERAGED_ETFS = data_filtering.get(
                'exclude_leveraged_etfs', False)
            for dead_key in ('min_market_cap', 'max_market_cap'):
                if dead_key in data_filtering:
                    print(f"Warning: data_filtering.{dead_key} is ignored — "
                          "Alpaca provides no market cap. Use min_dollar_volume / "
                          "max_margin_requirement / require_options instead.")

            # API parameters
            api = config_data.get('api', {})
            self.API_RATE_LIMIT_DELAY = api.get('rate_limit_delay', 0.1)

            # Storage backend selection
            self.STORAGE_BACKEND = config_data.get('storage_backend', 'postgres')

            # Data retention: old backtest results are deleted at the end of
            # every backtest run so the results table cannot grow without
            # bound. Set 'backtest_results_days' to 0 (or negative) to keep
            # everything.
            data_retention = config_data.get('data_retention', {})
            self.BACKTEST_RESULTS_RETENTION_DAYS = data_retention.get(
                'backtest_results_days', 30)
            print(
                f"Info: Backtest results retention = "
                f"{self.BACKTEST_RESULTS_RETENTION_DAYS} day(s)")

            # Walk-forward validation parameters
            walk_forward = config_data.get('walk_forward', {})
            self.WF_ENABLED = walk_forward.get('enabled', False)
            self.WF_IS_MONTHS = walk_forward.get('is_months', 6)
            self.WF_OOS_MONTHS = walk_forward.get('oos_months', 2)
            self.WF_STEP_MONTHS = walk_forward.get('step_months', 2)
            self.WF_MIN_WINDOWS = walk_forward.get('min_windows', 3)

            # Multi-strategy configuration: ordered list of enabled strategy
            # registry keys and static capital-allocation weights (sum 1.0).
            # Absent/missing keys default to the legacy RSI strategy so the
            # default behavior is unchanged (see MULTI_STRATEGY_PLAN.md).
            strategies_cfg = config_data.get('strategies', {})
            self.STRATEGIES_ENABLED = strategies_cfg.get(
                'enabled', ['rsi_mean_reversion'])
            self.STRATEGY_ALLOCATION = strategies_cfg.get('allocation', {})

            # Keep-alive mode: when true, container idles after completion
            # instead of exiting. Set KEEP_ALIVE=true in Coolify env vars;
            # leave unset on GCP Cloud Run to scale-to-zero after execution.
            self.KEEP_ALIVE = os.getenv(
                'KEEP_ALIVE', 'false').lower() in ('true', '1', 'yes')
            self.HEALTH_PORT = int(os.getenv('HEALTH_PORT', '8080'))
            # Daily schedule time in Eastern Time (HH:MM, 24h).
            # When set, the app auto-triggers a cycle at this time each day.
            # Leave empty to disable automatic scheduling.
            self.SCHEDULE_TIME = os.getenv('SCHEDULE_TIME', '').strip()
            print(
                f"Info: KEEP_ALIVE = {self.KEEP_ALIVE}, HEALTH_PORT = {self.HEALTH_PORT}, SCHEDULE_TIME = {self.SCHEDULE_TIME or '(disabled)'}")

            print(f"Info: Loaded configuration from {config_file}")

        except FileNotFoundError:
            print(
                f"Warning: Configuration file {config_file} not found. Using default values.")
            self.setup_trading_parameters()
            self.setup_backtesting_parameters()
        except json.JSONDecodeError as e:
            print(
                f"Error: Invalid JSON in {config_file}: {e}. Using default values.")
            self.setup_trading_parameters()
            self.setup_backtesting_parameters()

    def setup_trading_parameters(self):
        """Set up trading-related parameters (fallback method)."""
        # Trading mode
        self.PAPER_TRADE = True

        # Portfolio management
        self.MAX_POSITIONS = 10
        self.MAX_NEW_POSITIONS_PER_DAY = 2
        self.POSITION_SIZE_PCT = 0.1  # 10% per position
        self.MIN_CASH_PCT = 0.1  # 10% minimum cash

        # Risk management
        self.STOP_LOSS_PCT = 0.05  # 5% stop loss
        self.TAKE_PROFIT_PCT = 0.15  # 15% take profit
        self.MAX_HOLD_DAYS = 30  # Max 30 days per trade
        self.MIN_WIN_RATE = 0.7  # Minimum win rate of 70%
        self.ENABLE_SHORT_SELLING = False
        self.MAX_SHORT_LONG_RATIO = 0.30  # Max 30% short notional exposure

        # Only submit entry orders during regular trading hours.
        self.ENFORCE_RTH_ENTRIES = True
        # Max seconds to wait for a cancelled entry to settle (see above).
        self.ENTRY_CANCEL_SETTLE_SECONDS = 30.0
        # Max seconds to wait for a market entry to fill (see above).
        self.ENTRY_FILL_WAIT_SECONDS = 30.0

        # Queue off-hours entry signals for the next market open.
        self.QUEUE_OFF_HOURS_ENTRIES = True
        # Trading sessions a queued signal may span before expiring.
        self.PENDING_SIGNAL_MAX_AGE_DAYS = 1
        # Queued entries: first submit / last retry, in minutes after the open.
        self.QUEUED_ENTRY_START_DELAY_MINUTES = 5.0
        self.QUEUED_ENTRY_RETRY_MINUTES = 60.0

        # Portfolio risk controls (new entries only; see app/risk.py).
        self.MAX_DAILY_LOSS_PCT = 0.03
        self.MAX_DRAWDOWN_HALT_PCT = 0.15
        self.TRADING_HALTED = False

        self.INTRADAY_EXIT_TIME = "15:55"
        self.INTRADAY_EXIT_LEAD_MINUTES = 5

        # Cancel broker orders on symbols with no live position (orphans).
        self.CANCEL_ORPHAN_ORDERS = True

        # Keep-alive & health server defaults
        self.KEEP_ALIVE = os.getenv(
            'KEEP_ALIVE', 'false').lower() in ('true', '1', 'yes')
        self.HEALTH_PORT = int(os.getenv('HEALTH_PORT', '8080'))
        self.SCHEDULE_TIME = os.getenv('SCHEDULE_TIME', '').strip()

    def setup_backtesting_parameters(self):
        """Set up backtesting parameters (fallback method)."""
        self.BACKTEST_INIT_CASH = 10000
        self.BACKTEST_MONTHS = 6
        self.N_JOBS = -1  # -1 = use all available cores
        self.BACKTEST_SLIPPAGE_BPS = 5
        self.BACKTEST_COMMISSION_PER_SHARE = 0.0
        self.BACKTEST_SEC_FEE_BPS = 0.0278
        self.BACKTEST_START_DATE = datetime.now() - timedelta(days=self.BACKTEST_MONTHS * 30)

        # RSI optimization ranges
        self.RSI_FINE_TUNING_ENABLED = False
        self.RSI_PERIOD_RANGE = (3, 34, 10)
        self.RSI_LOWER_RANGE = (20, 41, 5)
        self.RSI_UPPER_RANGE = (60, 85, 5)

        # Walk-forward validation defaults
        self.WF_ENABLED = False
        self.WF_IS_MONTHS = 6
        self.WF_OOS_MONTHS = 2
        self.WF_STEP_MONTHS = 2
        self.WF_MIN_WINDOWS = 3

        # Multi-strategy defaults (legacy behavior: RSI strategy only)
        self.STRATEGIES_ENABLED = ['rsi_mean_reversion']
        self.STRATEGY_ALLOCATION = {}

    def setup_data_parameters(self):
        """Set up data filtering parameters (fallback handled in load_json_config)."""
        # Storage backend — only default to postgres if load_json_config did not
        # already set it (otherwise this would clobber the JSON-configured
        # backend).  load_json_config sets it from the JSON on success; on
        # config-file failure it is left unset here so we fall back to postgres.
        if not hasattr(self, 'STORAGE_BACKEND'):
            self.STORAGE_BACKEND = 'postgres'
        # Postgres connection string (used when STORAGE_BACKEND=postgres)
        self.DATABASE_URL = os.getenv('DATABASE_URL', '')

    def get_alpaca_config(self) -> Dict[str, str]:
        """
        Get Alpaca API configuration based on environment.

        Environment-specific key mapping:
        - dev: Uses ALPACA_DEV_PAPER_KEY/SECRET (always paper trading)
        - qa: Uses ALPACA_QA_PAPER_KEY/SECRET (always paper trading)
        - prod: Uses ALPACA_LIVE_KEY/SECRET for live trading, or QA paper for safety

        Returns:
            Dictionary with api_key, secret_key, and base_url
        """
        if self.ENVIRONMENT == 'dev':
            # Dev environment always uses paper trading
            return {
                'api_key': os.environ.get('ALPACA_DEV_PAPER_KEY', ''),
                'secret_key': os.environ.get('ALPACA_DEV_PAPER_SECRET', ''),
                'base_url': 'https://paper-api.alpaca.markets'
            }
        elif self.ENVIRONMENT == 'qa':
            # QA environment always uses paper trading
            return {
                'api_key': os.environ.get('ALPACA_QA_PAPER_KEY', ''),
                'secret_key': os.environ.get('ALPACA_QA_PAPER_SECRET', ''),
                'base_url': 'https://paper-api.alpaca.markets'
            }
        elif self.ENVIRONMENT == 'prod':
            # Prod environment can use either paper or live trading based on PAPER_TRADE setting
            if self.PAPER_TRADE:
                # Use QA paper account for prod paper trading as a safety measure
                return {
                    'api_key': os.environ.get('ALPACA_QA_PAPER_KEY', ''),
                    'secret_key': os.environ.get('ALPACA_QA_PAPER_SECRET', ''),
                    'base_url': 'https://paper-api.alpaca.markets'
                }
            else:
                # Use live trading account
                return {
                    'api_key': os.environ.get('ALPACA_LIVE_KEY', ''),
                    'secret_key': os.environ.get('ALPACA_LIVE_SECRET', ''),
                    'base_url': 'https://api.alpaca.markets'
                }
        else:
            # Fallback to dev paper account
            return {
                'api_key': os.environ.get('ALPACA_DEV_PAPER_KEY', ''),
                'secret_key': os.environ.get('ALPACA_DEV_PAPER_SECRET', ''),
                'base_url': 'https://paper-api.alpaca.markets'
            }

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary for logging."""
        return {
            'storage_backend': self.STORAGE_BACKEND,
            'paper_trade': self.PAPER_TRADE,
            'max_positions': self.MAX_POSITIONS,
            'max_new_positions_per_day': self.MAX_NEW_POSITIONS_PER_DAY,
            'position_size_pct': self.POSITION_SIZE_PCT,
            'min_cash_pct': self.MIN_CASH_PCT,
            'backtest_months': self.BACKTEST_MONTHS,
            'n_jobs': self.N_JOBS,
            'rsi_period_range': self.RSI_PERIOD_RANGE,
            'rsi_lower_range': self.RSI_LOWER_RANGE,
            'rsi_upper_range': self.RSI_UPPER_RANGE,
            'strategies_enabled': self.STRATEGIES_ENABLED,
            'min_volume': self.MIN_VOLUME,
            'min_price': self.MIN_PRICE,
            'max_price': self.MAX_PRICE
        }

# Global configuration instance
# Only instantiate after class definition is complete
globalConfig = Config()
