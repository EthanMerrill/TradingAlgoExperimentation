"""Config loading: defaults, fail-fast validation and typo warnings."""
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import mock_open, patch

import pytest

import config
from config import Config
from config_schema import ConfigError, declared_settings, unknown_keys
from data_provider import DataProvider

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


def _load(data, env="dev", **variables):
    """A Config built from ``data`` (a dict, or raw file text)."""
    raw = data if isinstance(data, str) else json.dumps(data)
    with patch.dict(os.environ, {"ENVIRONMENT": env, **variables}), \
            patch("builtins.open", mock_open(read_data=raw)):
        return Config()


def _load_missing(env):
    with patch.dict(os.environ, {"ENVIRONMENT": env}), \
            patch("builtins.open", side_effect=FileNotFoundError()):
        return Config()


@pytest.mark.parametrize("env", config.ENVIRONMENTS)
def test_shipped_files_load_without_warnings(env, capsys):
    with patch.dict(os.environ, {"ENVIRONMENT": env}):
        loaded = Config()
    loaded.validate_strategies()
    assert "unknown configuration key" not in capsys.readouterr().out


def test_missing_file_and_empty_file_give_identical_settings():
    """The fallback used to be a second, incomplete copy of the defaults."""
    missing, empty = _load_missing("dev"), _load({})
    names = declared_settings(Config)
    assert names
    for name in names:
        assert getattr(missing, name) == getattr(empty, name), name
    assert missing.MIN_NUM_TRADES == 3
    assert missing.API_RATE_LIMIT_DELAY == 0.1
    assert missing.to_dict() == empty.to_dict()


def test_mutable_defaults_are_not_shared():
    first, second = _load({}), _load({})
    first.STRATEGIES_ENABLED.append("other")
    first.STRATEGY_ALLOCATION["other"] = 1.0
    assert second.STRATEGIES_ENABLED == ["rsi_mean_reversion"]
    assert second.STRATEGY_ALLOCATION == {}


@pytest.mark.parametrize("path, value", [
    ("trading.position_size_pct", 10),          # meant 10%
    ("trading.position_size_pct", -0.1),
    ("trading.position_size_pct", 0),
    ("trading.stop_loss_pct", 5),
    ("trading.stop_loss_pct", None),
    ("trading.min_cash_pct", 1.5),
    ("trading.max_positions", -1),
    ("trading.max_positions", "10"),
    ("trading.max_positions", True),
    ("trading.max_daily_loss_pct", float("nan")),
    ("trading.halted", "true"),                 # was silently ignored
    ("trading.intraday_exit_time", "25:00"),
    ("trading.drawdown_baseline_date", "2999-01-01"),  # would hide any drawdown
    ("trading.drawdown_baseline_date", "yesterday"),
    ("backtesting.n_jobs", 0),
    ("rsi_optimization.period_range.step", 0),
    ("rsi_optimization.lower_range.start", 90),
    ("strategies.enabled", "momentum_rank"),
    ("strategies.enabled", ["a", "a"]),
    ("strategies.allocation", {"a": 0.7, "b": 0.4}),
    ("strategies.allocation", {"a": -0.1}),
    ("walk_forward.step_months", 0),
    ("data_filtering.min_price", 500),          # above max_price
])
def test_dangerous_values_stop_startup(path, value):
    data = value
    for part in reversed(path.split(".")):
        data = {part: data}
    with pytest.raises(ConfigError) as error:
        _load(data)
    assert ".".join(path.split(".")[:2]) in str(error.value)


def test_every_problem_is_reported_at_once():
    with pytest.raises(ConfigError) as error:
        _load({"trading": {"stop_loss_pct": 5, "max_positions": -1}})
    assert "stop_loss_pct" in str(error.value)
    assert "max_positions" in str(error.value)


@pytest.mark.parametrize("data", [
    [], "null", {"trading": []}, {"rsi_optimization": {"period_range": 5}}])
def test_wrong_shape_is_an_error_not_a_silent_default(data):
    with pytest.raises(ConfigError, match="must be a"):
        _load(data)


def test_allocation_may_sum_to_exactly_one():
    weights = {"a": 0.1, "b": 0.2, "c": 0.7}   # 0.9999999999999999
    assert _load({"strategies": {"allocation": weights}}
                 ).STRATEGY_ALLOCATION == weights


def test_prod_refuses_a_missing_or_broken_file():
    with pytest.raises(ConfigError, match="not found"):
        _load_missing("prod")
    with pytest.raises(ConfigError, match="Invalid JSON"):
        _load("{not json", env="prod")
    with pytest.raises(ConfigError):
        _load("null", env="prod")


@pytest.mark.parametrize("env", ["dev", "qa"])
def test_paper_environments_fall_back_to_defaults(env, capsys):
    assert _load_missing(env).LIVE_TRADING is False
    assert _load("{not json", env=env).MAX_POSITIONS == 10
    assert capsys.readouterr().out.count("Using default values") == 2


LIVE_URL = "https://api.alpaca.markets"
PAPER_URL = "https://paper-api.alpaca.markets"


@pytest.fixture(name="keys")
def _keys(monkeypatch):
    """Both accounts' keys; the config reads them on demand."""
    for account in ("LIVE", "QA_PAPER"):
        monkeypatch.setenv(f"ALPACA_{account}_KEY", account)
        monkeypatch.setenv(f"ALPACA_{account}_SECRET", "x")


def _broker_is_paper(loaded):
    """The ``paper`` flag the order-placing client is created with."""
    with patch("data_provider.globalConfig", loaded), \
            patch("data_provider.StockHistoricalDataClient"), \
            patch("data_provider.TradingClient") as client:
        assert DataProvider().trading_client is client.return_value
    return client.call_args.kwargs["paper"]


@pytest.mark.usefixtures("keys")
def test_live_trading_switches_keys_and_endpoint_together():
    live = _load({}, env="prod", LIVE_TRADING="true")
    assert live.LIVE_TRADING is True
    assert _broker_is_paper(live) is False
    assert live.get_alpaca_config()["base_url"] == LIVE_URL
    assert live.get_alpaca_config()["api_key"] == "LIVE"  # pragma: allowlist secret


@pytest.mark.usefixtures("keys")
@pytest.mark.parametrize("value", ["", "false", "0", "No"])
def test_prod_is_on_paper_until_live_trading_is_turned_on(value):
    paper = _load({}, env="prod", LIVE_TRADING=value)
    assert paper.LIVE_TRADING is False
    assert _broker_is_paper(paper) is True
    assert paper.get_alpaca_config()["base_url"] == PAPER_URL
    assert paper.get_alpaca_config()["api_key"] == "QA_PAPER"  # pragma: allowlist secret


def test_the_old_switches_cannot_turn_on_live_trading(capsys):
    old = _load({"trading": {"paper_trade": False}}, env="prod",
                PAPER_TRADE="false")
    assert old.LIVE_TRADING is False
    out = capsys.readouterr().out
    assert "trading.paper_trade is ignored" in out
    assert "PAPER_TRADE is ignored" in out


@pytest.mark.parametrize("env", ["dev", "qa", "typo"])
def test_live_trading_is_refused_outside_prod(env):
    with pytest.raises(ConfigError, match="Only prod"):
        _load({}, env=env, LIVE_TRADING="true")


def test_unclear_live_trading_value_stops_startup():
    with pytest.raises(ConfigError, match="LIVE_TRADING"):
        _load({}, env="prod", LIVE_TRADING="ture")


def test_unknown_keys_are_warned_about(capsys):
    _load({"trading": {"max_postions": 5, "_comment": "why"},
           "retention": 1, "strategies": {"allocation": {"any_name": 0.5}}})
    out = capsys.readouterr().out
    assert "unknown configuration key 'trading.max_postions'" in out
    assert "unknown configuration key 'retention'" in out
    assert "_comment" not in out
    assert "not enabled: ['any_name']" in out


def test_retired_market_cap_keys_are_explained(capsys):
    _load({"data_filtering": {"min_market_cap": 1}})
    assert "min_market_cap is ignored" in capsys.readouterr().out


def test_unknown_enabled_strategy_is_reported_on_request():
    loaded = _load({"strategies": {"enabled": ["momentum_rnk"]}})
    with pytest.raises(ConfigError, match="momentum_rnk"):
        loaded.validate_strategies()


@pytest.mark.parametrize("value", ["9am", "24:00", "16:60", "16"])
def test_bad_schedule_time_stops_startup(value):
    """The scheduler used to log an error every minute and never run."""
    with patch.dict(os.environ, {"SCHEDULE_TIME": value}), \
            pytest.raises(ConfigError, match="SCHEDULE_TIME"):
        _load({})


def test_backtest_window_moves_with_the_clock():
    """KEEP_ALIVE processes run for weeks; the window must not stretch."""
    loaded = _load({"backtesting": {"months": 2}})
    later = datetime(2030, 1, 31)
    with patch("config.datetime") as clock:
        clock.now.return_value = later
        assert loaded.BACKTEST_START_DATE == later - timedelta(days=60)


def test_shipped_files_have_no_unknown_keys():
    for path in (CONFIG_DIR / f"{env}.json" for env in config.ENVIRONMENTS):
        assert not unknown_keys(Config, json.loads(path.read_text())), path


@pytest.mark.parametrize("hard, soft", [(0.05, 0.08), (0.08, 0.08), (1.0, 0.08)])
def test_unusable_drawdown_limits_stop_startup(hard, soft):
    """They would make the risk guard block every entry, silently and forever."""
    trading = {"max_drawdown_halt_pct": hard, "drawdown_soft_limit_pct": soft}
    _load({"trading": trading})                       # unused while it is off
    _load({"trading": {**trading, "max_drawdown_halt_pct": 0,
                       "drawdown_self_recovery": True}})
    with pytest.raises(ConfigError, match="drawdown_soft_limit_pct"):
        _load({"trading": {**trading, "drawdown_self_recovery": True}})
