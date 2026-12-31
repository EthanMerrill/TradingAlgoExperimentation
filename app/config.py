"""
Configuration module for the trading algorithm.

Trading parameters come from ``config/<environment>.json``; credentials and
deployment switches come from environment variables.

To add a config key, add one ``setting(...)`` line to :class:`Config`. The
default lives there and nowhere else; the JSON files only need the key when an
environment should differ from it.
"""
import json
import os
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

from config_schema import (
    ConfigError,
    boolean,
    clock_time,
    count,
    env_flag,
    fraction,
    integer,
    load_settings,
    mapping,
    non_negative,
    optional,
    past_date,
    positive,
    positive_count,
    positive_fraction,
    range_setting,
    setting,
    string_list,
    text,
    unknown_keys,
    weights,
    worker_count,
)

# Load environment variables from .env file
load_dotenv()

ENVIRONMENTS = ('dev', 'qa', 'prod')

# Alpaca account -> (API key variable, secret variable).
_CREDENTIAL_VARS = {
    'dev': ('ALPACA_DEV_PAPER_KEY', 'ALPACA_DEV_PAPER_SECRET'),
    'qa': ('ALPACA_QA_PAPER_KEY', 'ALPACA_QA_PAPER_SECRET'),
    'live': ('ALPACA_LIVE_KEY', 'ALPACA_LIVE_SECRET'),
}
_PAPER_URL = 'https://paper-api.alpaca.markets'
_LIVE_URL = 'https://api.alpaca.markets'

# Keys that used to be read; explain rather than call them typos.
_NO_MARKET_CAP = (
    "Alpaca provides no market cap. Use min_dollar_volume / "
    "max_margin_requirement / require_options instead.")
_RETIRED_KEYS = {
    'data_filtering.min_market_cap': _NO_MARKET_CAP,
    'data_filtering.max_market_cap': _NO_MARKET_CAP,
    'trading.paper_trade':
        "only the LIVE_TRADING environment variable selects live trading.",
}


class Config:
    """Configuration for the trading algorithm (use ``globalConfig``)."""

    # ----- trading ---------------------------------------------------------
    MAX_POSITIONS: int = setting('trading.max_positions', 10, count)
    MAX_NEW_POSITIONS_PER_DAY: int = setting(
        'trading.max_new_positions', 2, count)
    POSITION_SIZE_PCT: float = setting(
        'trading.position_size_pct', 0.1, positive_fraction)
    MIN_CASH_PCT: float = setting('trading.min_cash_pct', 0.1, fraction)
    STOP_LOSS_PCT: float = setting(
        'trading.stop_loss_pct', 0.05, positive_fraction)
    TAKE_PROFIT_PCT: float = setting(
        'trading.take_profit_pct', 0.15, positive_fraction)
    MAX_HOLD_DAYS: int = setting('trading.max_hold_days', 30, positive_count)
    MIN_WIN_RATE: float = setting('trading.min_win_rate', 0.7, fraction)
    MIN_NUM_TRADES: int = setting('trading.min_num_trades', 3, count)
    ENABLE_SHORT_SELLING: bool = setting(
        'trading.enable_short_selling', False, boolean)
    MAX_SHORT_LONG_RATIO: float = setting(
        'trading.max_short_long_ratio', 0.30, fraction)

    # Only submit entry orders during regular trading hours. Off-hours
    # submissions queue at the broker and produce phantom positions recorded
    # at estimated prices.
    ENFORCE_RTH_ENTRIES: bool = setting(
        'trading.enforce_rth_entries', True, boolean)
    # Max seconds to wait for a cancelled, unconfirmed entry order to reach a
    # terminal status. If it still hasn't settled, the order goes on the
    # unsettled-entry watch list (resolved on later ticks).
    ENTRY_CANCEL_SETTLE_SECONDS: float = setting(
        'trading.entry_cancel_settle_seconds', 30.0, non_negative, float)
    # Max seconds to wait for a market ENTRY to fill before cancelling it.
    # Right after the open Alpaca can take 10s+ just to route an order; 5s
    # cancelled every momentum_rank buy on 2026-11-16.
    ENTRY_FILL_WAIT_SECONDS: float = setting(
        'trading.entry_fill_wait_seconds', 30.0, non_negative, float)

    # Queue entry signals generated outside regular trading hours and submit
    # them at the next market open instead of dropping them.
    QUEUE_OFF_HOURS_ENTRIES: bool = setting(
        'trading.queue_off_hours_entries', True, boolean)
    # Pending signals expire once more than this many trading sessions have
    # opened since they were queued (see flush_queued_entries).
    PENDING_SIGNAL_MAX_AGE_DAYS: int = setting(
        'trading.pending_signal_max_age_days', 1, count)
    # Queued entries are first submitted this many minutes after the open
    # (Alpaca paper leaves market orders 'new' for 30s+ in the opening
    # minute), and an entry that fails to fill is retried on later ticks until
    # QUEUED_ENTRY_RETRY_MINUTES after the open.
    QUEUED_ENTRY_START_DELAY_MINUTES: float = setting(
        'trading.queued_entry_start_delay_minutes', 5.0, non_negative, float)
    QUEUED_ENTRY_RETRY_MINUTES: float = setting(
        'trading.queued_entry_retry_minutes', 60.0, non_negative, float)

    # Portfolio risk controls (new entries only; see app/risk.py). 0 turns a
    # limit off.
    MAX_DAILY_LOSS_PCT: float = setting(
        'trading.max_daily_loss_pct', 0.03, fraction)
    MAX_DRAWDOWN_HALT_PCT: float = setting(
        'trading.max_drawdown_halt_pct', 0.15, fraction)
    # Measure the drawdown only from equity recorded on or after this date (ET).
    # Set it to restart the limit after a halt has been reviewed: the old high
    # stays on record but no longer counts. null = the whole history.
    DRAWDOWN_BASELINE_DATE: Optional[str] = setting(
        'trading.drawdown_baseline_date', None, optional(past_date))
    # Drawdown control. With self-recovery off (default) a breach of the hard
    # limit halts entries until equity recovers or a person intervenes; on, it
    # halts for a cool-off and then resumes at the exposure floor.
    DRAWDOWN_SELF_RECOVERY: bool = setting(
        'trading.drawdown_self_recovery', False, boolean)
    DRAWDOWN_SOFT_LIMIT_PCT: float = setting(
        'trading.drawdown_soft_limit_pct', 0.08, fraction)
    DRAWDOWN_EXPOSURE_FLOOR: float = setting(
        'trading.drawdown_exposure_floor', 0.25, positive_fraction)
    DRAWDOWN_COOLOFF_SESSIONS: int = setting(
        'trading.drawdown_cooloff_sessions', 10, positive_count)
    DRAWDOWN_WINDOW_SESSIONS: int = setting(
        'trading.drawdown_window_sessions', 252, positive_count)
    # Optional size caps, 0 = off: equity lost if the stop is hit, and the
    # annual volatility one position may add.
    RISK_PER_TRADE_PCT: float = setting('trading.risk_per_trade_pct', 0.0, fraction)
    POSITION_VOL_TARGET_PCT: float = setting(
        'trading.position_vol_target_pct', 0.0, fraction)
    # Portfolio rebalances: relative drift tolerated before a holding is
    # resized, and how long to wait for sale proceeds before buying.
    REBALANCE_BAND_PCT: float = setting('trading.rebalance_band_pct', 0.20, fraction)
    REBALANCE_CASH_WAIT_SECONDS: float = setting(
        'trading.rebalance_cash_wait_seconds', 20, non_negative)
    TRADING_HALTED: bool = setting('trading.halted', False, boolean)

    # Intraday forced-exit time (ET) and lead minutes.
    INTRADAY_EXIT_TIME: str = setting(
        'trading.intraday_exit_time', '15:55', clock_time)
    INTRADAY_EXIT_LEAD_MINUTES: int = setting(
        'trading.intraday_exit_lead_minutes', 5, non_negative)

    # Reconcile cancels broker orders whose symbol has no live position (orphan
    # legs) — a resting sell on a flat symbol can open a short.
    CANCEL_ORPHAN_ORDERS: bool = setting(
        'trading.cancel_orphan_orders', True, boolean)

    # ----- backtesting -----------------------------------------------------
    BACKTEST_INIT_CASH: float = setting(
        'backtesting.init_cash', 10000, positive)
    BACKTEST_MONTHS: int = setting('backtesting.months', 6, positive)
    N_JOBS: int = setting('backtesting.n_jobs', -1, worker_count)
    # Execution-cost model for backtests (applied adversely per fill)
    BACKTEST_SLIPPAGE_BPS: float = setting(
        'backtesting.slippage_bps', 5, non_negative)
    BACKTEST_COMMISSION_PER_SHARE: float = setting(
        'backtesting.commission_per_share', 0.0, non_negative)
    BACKTEST_SEC_FEE_BPS: float = setting(
        'backtesting.sec_fee_bps', 0.0278, non_negative)

    # ----- RSI optimization ------------------------------------------------
    # Two-stage (coarse + fine) optimization
    RSI_FINE_TUNING_ENABLED: bool = setting(
        'rsi_optimization.fine_tuning_enabled', False, boolean)
    # (start, stop, step) grids; stop is exclusive.
    RSI_PERIOD_RANGE: Tuple[int, int, int] = range_setting(
        'rsi_optimization.period_range', (3, 34, 10))
    RSI_LOWER_RANGE: Tuple[int, int, int] = range_setting(
        'rsi_optimization.lower_range', (20, 41, 5))
    RSI_UPPER_RANGE: Tuple[int, int, int] = range_setting(
        'rsi_optimization.upper_range', (60, 85, 5))

    # ----- data filtering --------------------------------------------------
    MIN_VOLUME: int = setting('data_filtering.min_volume', 1000000, non_negative)
    MAX_VOLUME: Optional[int] = setting(
        'data_filtering.max_volume', None, optional(positive))
    MIN_PRICE: float = setting('data_filtering.min_price', 15.0, non_negative)
    MAX_PRICE: float = setting('data_filtering.max_price', 200.0, positive)
    # Alpaca exposes no market cap, so size/quality is filtered with proxies it
    # does expose. All default to off (None / False). Volume-based thresholds
    # use the account's data feed (IEX on the free plan, a few percent of
    # consolidated volume).
    MIN_DOLLAR_VOLUME: Optional[float] = setting(
        'data_filtering.min_dollar_volume', None, optional(non_negative))
    MAX_MARGIN_REQUIREMENT: Optional[float] = setting(
        'data_filtering.max_margin_requirement', None, optional(positive))
    REQUIRE_OPTIONS: bool = setting(
        'data_filtering.require_options', False, boolean)
    EXCLUDE_LEVERAGED_ETFS: bool = setting(
        'data_filtering.exclude_leveraged_etfs', False, boolean)

    # ----- API, storage, retention -----------------------------------------
    API_RATE_LIMIT_DELAY: float = setting(
        'api.rate_limit_delay', 0.1, non_negative)
    STORAGE_BACKEND: str = setting('storage_backend', 'postgres', text)
    # Old backtest results are deleted at the end of every backtest run so the
    # results table cannot grow without bound; 0 or negative keeps everything.
    BACKTEST_RESULTS_RETENTION_DAYS: int = setting(
        'data_retention.backtest_results_days', 30, integer)

    # ----- walk-forward validation -----------------------------------------
    WF_ENABLED: bool = setting('walk_forward.enabled', False, boolean)
    WF_IS_MONTHS: int = setting('walk_forward.is_months', 6, positive_count)
    WF_OOS_MONTHS: int = setting('walk_forward.oos_months', 2, positive_count)
    WF_STEP_MONTHS: int = setting('walk_forward.step_months', 2, positive_count)
    WF_MIN_WINDOWS: int = setting('walk_forward.min_windows', 3, positive_count)

    # ----- strategies ------------------------------------------------------
    # Ordered registry keys of the enabled strategies and their static capital
    # weights. The default is the legacy RSI strategy alone.
    STRATEGIES_ENABLED: List[str] = setting(
        'strategies.enabled', ['rsi_mean_reversion'], string_list)
    # Weekly live-vs-research evaluation (fields: evaluation/settings.py).
    EVALUATION: Dict[str, Any] = setting('evaluation', {}, mapping)
    STRATEGY_ALLOCATION: Dict[str, float] = setting(
        'strategies.allocation', {}, weights)

    def __init__(self) -> None:
        self.load_environment_variables()
        self.load_json_config()

    def load_environment_variables(self) -> None:
        """Read the environment name and deployment switches.

        Alpaca credentials stay in the environment and are read on demand by
        :meth:`get_alpaca_config`: ALPACA_DEV_PAPER_*, ALPACA_QA_PAPER_* and,
        for live trading only, ALPACA_LIVE_* (each with a KEY and a SECRET).
        """
        self.ENVIRONMENT: str = os.getenv('ENVIRONMENT', 'dev').lower()
        if self.ENVIRONMENT not in ENVIRONMENTS:
            print(
                f"Warning: Invalid ENVIRONMENT value '{self.ENVIRONMENT}'. "
                "Must be 'dev', 'qa', or 'prod'. Defaulting to 'dev'.")
            self.ENVIRONMENT = 'dev'

        # The only switch between paper and real money. Everything else (keys,
        # endpoint, logs, /health, the dashboard badge) follows it.
        self.LIVE_TRADING: bool = env_flag(
            'LIVE_TRADING', os.getenv('LIVE_TRADING'))
        if self.LIVE_TRADING and self.ENVIRONMENT != 'prod':
            raise ConfigError(
                "LIVE_TRADING is on, but ENVIRONMENT is "
                f"'{self.ENVIRONMENT}'. Only prod may trade real money.")
        if os.getenv('PAPER_TRADE'):
            print("Warning: PAPER_TRADE is ignored — " +
                  _RETIRED_KEYS['trading.paper_trade'])

        required_vars = self._credential_vars()
        missing_vars = [var for var in required_vars if not os.getenv(var)]
        if missing_vars:
            print(
                f"Warning: Missing required environment variables for {self.ENVIRONMENT} environment: {missing_vars}")
            print("Set these environment variables for the algorithm to work properly.")

        # Postgres connection string (used when STORAGE_BACKEND=postgres):
        # postgresql://user:password@host:port/dbname
        self.DATABASE_URL: str = os.getenv('DATABASE_URL', '')
        if not self.DATABASE_URL:
            print("Info: Optional environment variable DATABASE_URL not set.")

        # Never print the secret value itself — only whether it is present.
        # (This previously echoed the full key, including the LIVE key in prod.)
        secret_env = required_vars[1]
        print(
            f"Info: Running in '{self.ENVIRONMENT}' environment. "
            f"Alpaca secret ({secret_env}): "
            f"{'loaded' if os.getenv(secret_env) else 'Not Set'}")

        # Keep-alive mode: when true, container idles after completion instead
        # of exiting. Set KEEP_ALIVE=true in Coolify env vars; leave unset on
        # GCP Cloud Run to scale-to-zero after execution.
        self.KEEP_ALIVE: bool = os.getenv(
            'KEEP_ALIVE', 'false').lower() in ('true', '1', 'yes')
        self.HEALTH_PORT: int = int(os.getenv('HEALTH_PORT', '8080'))
        # Where failure alerts go, and the outside monitor to ping while the
        # app is healthy (app/alerts.py). Both URLs are secrets: never log
        # them. Empty turns each one off.
        self.ALERT_URL: str = os.getenv('ALERT_URL', '').strip()
        self.ALERT_HEARTBEAT_URL: str = os.getenv(
            'ALERT_HEARTBEAT_URL', '').strip()
        # Daily schedule time in Eastern Time (HH:MM, 24h). When set, the app
        # auto-triggers a cycle at this time each day. Empty disables it.
        self.SCHEDULE_TIME: str = os.getenv('SCHEDULE_TIME', '').strip()
        if self.SCHEDULE_TIME:
            error = clock_time(self.SCHEDULE_TIME)
            if error:
                raise ConfigError(
                    f"SCHEDULE_TIME = {self.SCHEDULE_TIME!r} {error}")

    def load_json_config(self) -> None:
        """Load and validate ``config/<environment>.json``.

        A missing or unreadable file falls back to the declared defaults in
        dev and qa. In prod it is fatal: silently trading real money on
        defaults nobody chose is worse than not starting. An unsafe value is
        fatal everywhere.
        """
        config_file = self._config_file()
        data, loaded = self._read_json(config_file)
        problems = load_settings(self, data)
        if not problems:
            problems = self._cross_field_problems()
        if problems:
            raise ConfigError(
                f"Invalid configuration in {config_file}:\n  - "
                + "\n  - ".join(problems))

        self._warn_about_ignored_keys(data)
        print(
            f"Info: Backtest results retention = "
            f"{self.BACKTEST_RESULTS_RETENTION_DAYS} day(s)")
        print(
            f"Info: KEEP_ALIVE = {self.KEEP_ALIVE}, HEALTH_PORT = {self.HEALTH_PORT}, "
            f"SCHEDULE_TIME = {self.SCHEDULE_TIME or '(disabled)'}")
        if loaded:
            print(f"Info: Loaded configuration from {config_file}")

    def _config_file(self) -> str:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(root, 'config', f'{self.ENVIRONMENT}.json')

    def _read_json(self, config_file: str) -> Tuple[Any, bool]:
        """(content, True), or ({}, False) when dev/qa fall back to defaults."""
        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                return json.load(f), True
        except FileNotFoundError as e:
            problem = f"Configuration file {config_file} not found"
            cause: Exception = e
        except json.JSONDecodeError as e:
            problem = f"Invalid JSON in {config_file}: {e}"
            cause = e
        if self.ENVIRONMENT == 'prod':
            raise ConfigError(
                f"{problem}. Refusing to run prod on default values.") from cause
        print(f"Warning: {problem}. Using default values.")
        return {}, False

    def _cross_field_problems(self) -> List[str]:
        """Values that are fine alone but not together."""
        problems = []
        if self.MIN_PRICE > self.MAX_PRICE:
            problems.append(
                f"data_filtering.min_price ({self.MIN_PRICE}) is above "
                f"max_price ({self.MAX_PRICE})")
        if self.MAX_VOLUME is not None and self.MIN_VOLUME > self.MAX_VOLUME:
            problems.append(
                f"data_filtering.min_volume ({self.MIN_VOLUME}) is above "
                f"max_volume ({self.MAX_VOLUME})")
        if self.DRAWDOWN_SELF_RECOVERY and self.MAX_DRAWDOWN_HALT_PCT > 0 and not (
                self.DRAWDOWN_SOFT_LIMIT_PCT < self.MAX_DRAWDOWN_HALT_PCT < 1):
            # The risk guard would fail closed on every check: no entries, ever.
            problems.append(
                f"trading.drawdown_soft_limit_pct ({self.DRAWDOWN_SOFT_LIMIT_PCT}) "
                f"must be below max_drawdown_halt_pct "
                f"({self.MAX_DRAWDOWN_HALT_PCT}), and that below 1, when "
                "drawdown_self_recovery is on")
        return problems

    def _warn_about_ignored_keys(self, data: Dict[str, Any]) -> None:
        for key in unknown_keys(type(self), data):
            if key in _RETIRED_KEYS:
                print(f"Warning: {key} is ignored — {_RETIRED_KEYS[key]}")
            else:
                print(f"Warning: unknown configuration key '{key}' is ignored "
                      "(typo?)")
        unused = set(self.STRATEGY_ALLOCATION) - set(self.STRATEGIES_ENABLED)
        if unused:
            print("Warning: strategies.allocation has weights for strategies "
                  f"that are not enabled: {sorted(unused)}")

    def validate_strategies(self) -> None:
        """Raise when an enabled strategy is not registered.

        Called at startup rather than while loading: the strategy modules
        import ``globalConfig`` themselves.
        """
        # pylint: disable=import-outside-toplevel
        from strategies.registry import get_strategy
        unknown = []
        for name in self.STRATEGIES_ENABLED:
            try:
                get_strategy(name)
            except ValueError as e:
                unknown.append(str(e))
        if unknown:
            raise ConfigError(
                "strategies.enabled: " + "; ".join(unknown))

    @property
    def BACKTEST_START_DATE(self) -> datetime:  # pylint: disable=invalid-name
        """Start of the backtest window, relative to *now*.

        Computed on every read: the process stays up for weeks (KEEP_ALIVE),
        and a date fixed at import made the window grow by a day per day.
        """
        return datetime.now() - timedelta(days=self.BACKTEST_MONTHS * 30)

    def _credential_vars(self) -> Tuple[str, str]:
        """Names of the (key, secret) variables of the account in use."""
        if self.LIVE_TRADING:
            return _CREDENTIAL_VARS['live']
        return _CREDENTIAL_VARS['dev' if self.ENVIRONMENT == 'dev' else 'qa']

    def get_alpaca_config(self) -> Dict[str, str]:
        """
        Get the Alpaca credentials and endpoint of the account in use.

        - LIVE_TRADING on (prod only): ALPACA_LIVE_KEY/SECRET
        - otherwise paper: ALPACA_DEV_PAPER_* in dev, ALPACA_QA_PAPER_* in qa
          and in prod

        Returns:
            Dictionary with api_key, secret_key, and base_url
        """
        key_var, secret_var = self._credential_vars()
        return {
            'api_key': os.environ.get(key_var, ''),
            'secret_key': os.environ.get(secret_var, ''),
            'base_url': _LIVE_URL if self.LIVE_TRADING else _PAPER_URL,
        }

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary for logging."""
        return {
            'storage_backend': self.STORAGE_BACKEND,
            'live_trading': self.LIVE_TRADING,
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
