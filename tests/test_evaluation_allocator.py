"""Settings, allocator, weekly runner, persistence and endpoint."""
import base64
import json
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import numpy as np
import pandas as pd
import pytest

from evaluation import allocator, history
from evaluation.performance import collect_trades
from evaluation.runner import iso_week, run_weekly_evaluation
from evaluation.settings import EvaluationSettings
from quant import allocation
from evaluation_fakes import (
    MOM, RSI, FakeStorage, make_config, snapshot_row, trade_history, trade_row,
    write_expectations)
from storage.backend import trim_entry_id

BASE = {RSI: 0.75, MOM: 0.25}
NO_RETURNS = pd.DataFrame()
MONDAY = date(2026, 6, 29)


def correlated_returns(days=250, vols=(0.02, 0.005)):
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(0, 1, (days, 2)) * vols, columns=[RSI, MOM])


# -- settings ---------------------------------------------------------------

def test_bad_settings_keep_safe_defaults():
    out = EvaluationSettings.from_config(make_config(
        mode="live", min_trades=1, watch_evidence=True, nonsense=1,
        max_weekly_change=0.1, limits={RSI: {"max": 3}}))
    assert out.mode == "shadow" and out.min_trades == 20 and out.limits == {}
    assert out.watch_evidence == 5.0 and out.max_weekly_change == 0.1
    assert EvaluationSettings.from_config(Mock()) == EvaluationSettings()


# -- weights ----------------------------------------------------------------

@pytest.mark.parametrize("alloc", [
    BASE, {}, {RSI: 0.6}, {RSI: 0.5, MOM: 0}, {RSI: 0.9, MOM: 0.4}, {RSI: 1.0}])
def test_base_weights_match_the_engine(alloc):
    import trading_engine
    config = make_config()
    config.STRATEGY_ALLOCATION = alloc
    with patch.object(trading_engine, "globalConfig", config):
        budgets = trading_engine.TradingEngine._strategy_budgets(Mock(), 1.0)
    assert allocator.base_weights(config) == pytest.approx(budgets)


def test_healthy_weights_equal_base():
    out = allocator.recommend_weights(BASE, {}, {}, NO_RETURNS, EvaluationSettings())
    assert out == BASE


def test_step_limit_floor_and_recovery():
    settings, ratios, path = EvaluationSettings(), {}, []
    for multiplier in [0.25] * 10 + [1.0] * 10:
        out = allocator.recommend_weights(
            BASE, {RSI: multiplier}, ratios, NO_RETURNS, settings)
        ratios = {n: out[n] / BASE[n] for n in BASE}
        path.append(out[RSI])
    assert path[0] == pytest.approx(0.6)
    assert min(path) == pytest.approx(0.25 * 0.75)
    assert path[-1] == 0.75
    steps = np.divide(path[1:], path[:-1])
    assert steps.min() >= 0.8 - 1e-5 and steps.max() <= 1.2 + 1e-5


def test_allocation_rule_only_removes_risk_unless_max_is_raised():
    returns = correlated_returns()
    calm = EvaluationSettings(allocation_rule="inverse_vol_63")
    out = allocator.recommend_weights(BASE, {}, {}, returns, calm)
    assert 0.6 <= out[RSI] < 0.75 and out[MOM] == 0.25
    raised = EvaluationSettings(allocation_rule="inverse_vol_63", limits={MOM: {"max": 0.5}})
    out = allocator.recommend_weights(BASE, {}, {}, returns, raised)
    assert 0.25 < out[MOM] <= 0.30 + 1e-9
    assert sum(out.values()) <= 1.0 + 1e-6
    # Too little shared history, or the default rule: no change.
    assert allocator.recommend_weights(BASE, {}, {}, correlated_returns(59), calm) == BASE
    assert allocator.recommend_weights(BASE, {}, {}, returns, EvaluationSettings()) == BASE


def test_live_rule_is_the_one_the_lab_backtests():
    returns = correlated_returns()
    for name, rule in allocation.RULES.items():
        expected = rule(pd.Series(BASE), returns)
        assert allocator.rule_weights(name, BASE, returns) == pytest.approx(expected.to_dict()), name


def test_live_returns_replace_the_backtest_from_their_first_day():
    days = pd.bdate_range("2026-01-05", periods=6)
    modelled = pd.DataFrame({RSI: 0.01, MOM: 0.02}, index=days)
    live = {RSI: pd.Series([-0.5, 0.5], index=[d.date() for d in days[3:5]]),
            MOM: pd.Series(dtype=float)}
    out = history.spliced_returns(live, modelled)
    assert out[RSI].tolist()[:5] == [0.01, 0.01, 0.01, -0.5, 0.5] and np.isnan(out[RSI].iloc[5])
    assert out[MOM].tolist() == [0.02] * 6


def test_every_rule_is_recorded_each_week(expectations, tmp_path):
    past = correlated_returns()
    past.index = pd.bdate_range(end="2026-06-26", periods=len(past), name="date")
    # A row from the evaluated week must not be used.
    past.loc[pd.Timestamp(MONDAY)] = [9.0, 9.0]
    past.to_csv(tmp_path / "h.csv")
    storage = losing_storage()
    storage.snapshots = []
    rows = by_name(run_weekly_evaluation(
        storage, make_config(expectations, history_path=str(tmp_path / "h.csv")), MONDAY))
    details = rows[MOM]["details"]
    assert set(details["rule_weights"]) == set(allocation.RULES)
    assert details["rule_weights"]["fixed"] == 0.25 < details["rule_weights"]["inverse_vol_63"]
    assert details["n_track_days"] == len(past) - 1 and abs(details["score"]) < 5
    assert rows[MOM]["applied_weight"] == 0.25


# -- weekly run -------------------------------------------------------------

@pytest.fixture(name="expectations")
def _expectations(tmp_path):
    return write_expectations(tmp_path / "e.json", **{RSI: None, MOM: None})


def losing_storage():
    return FakeStorage(trade_history(-0.03) + trade_history(0.01, strategy=MOM),
                       [snapshot_row(MONDAY - timedelta(5 - i), 10.0 * i)
                        for i in range(4)])


def by_name(result):
    return {row["strategy_name"]: row for row in result["strategies"]}


def test_shadow_records_but_does_not_apply(expectations):
    storage, config = losing_storage(), make_config(expectations)
    result = run_weekly_evaluation(storage, config, MONDAY)
    assert result["status"] == "computed" and result["persisted"]
    rows = by_name(result)
    assert rows[RSI]["status"] == "degraded" and rows[MOM]["status"] == "healthy"
    assert rows[RSI]["recommended_weight"] == pytest.approx(0.6)
    assert rows[RSI]["applied_weight"] == 0.75
    assert rows[RSI]["details"]["health"]["open_mean_return"] == pytest.approx(-0.1)
    assert allocator.current_weights(storage, config) == BASE
    json.dumps(result)


def test_same_week_is_idempotent_and_deterministic(expectations):
    storage, config = losing_storage(), make_config(expectations)
    first = run_weekly_evaluation(storage, config, MONDAY)
    storage.trades = trade_history(0.05)
    again = run_weekly_evaluation(storage, config, MONDAY + timedelta(4))
    assert again["status"] == "cached"
    assert by_name(again) == by_name(first)
    # A fresh store evaluated on Friday sees the same data as on Monday.
    friday = run_weekly_evaluation(
        losing_storage(), config, datetime(2026, 7, 3, 16))
    assert by_name(friday) == by_name(first)


def test_active_mode_applies_gradually_and_shadow_reverts(expectations):
    storage = losing_storage()
    shadow = make_config(expectations)
    active = make_config(expectations, mode="active")
    for week in range(3):
        run_weekly_evaluation(storage, shadow, MONDAY + timedelta(weeks=week))
    # Flipping the switch changes nothing until an active evaluation exists...
    assert allocator.current_weights(storage, active) == BASE
    # ...and the first step starts at the base, not at the shadow weight.
    run_weekly_evaluation(storage, active, MONDAY + timedelta(weeks=3))
    assert allocator.current_weights(storage, active)[RSI] == pytest.approx(0.6)
    run_weekly_evaluation(storage, active, MONDAY + timedelta(weeks=4))
    assert allocator.current_weights(storage, active)[RSI] == pytest.approx(0.48)
    active.STRATEGY_ALLOCATION = {RSI: 0.5, MOM: 0.25}
    assert allocator.current_weights(storage, active)[RSI] == pytest.approx(0.32)
    assert allocator.current_weights(storage, shadow) == BASE


def test_failures_never_reach_the_trading_cycle(expectations):
    config = make_config(expectations, mode="active")
    broken = Mock()
    broken.load_strategy_evaluations.side_effect = RuntimeError("db down")
    assert run_weekly_evaluation(broken, config, MONDAY)["status"] == "error"
    assert allocator.current_weights(broken, config) == BASE
    assert run_weekly_evaluation(Mock(), Mock(), MONDAY)["status"] == "skipped"
    storage = losing_storage()
    storage.load_closed_trades = lambda limit: None
    assert run_weekly_evaluation(storage, config, MONDAY)["status"] == "skipped"
    assert storage.rows == {}
    assert run_weekly_evaluation(
        storage, make_config(mode="off"), MONDAY)["status"] == "skipped"


def test_missing_expectations_leave_weights_alone():
    result = run_weekly_evaluation(losing_storage(), make_config(), MONDAY)
    assert result["issues"] == ["expectations file not found"]
    assert all(r["recommended_weight"] == r["base_weight"]
               for r in result["strategies"])


def test_iso_week_sorts_across_the_year_end():
    assert iso_week(date(2026, 12, 31)) == "2026-W53" < iso_week(date(2027, 1, 4))


# -- persistence ------------------------------------------------------------

def make_postgres():
    from storage.postgres import PostgresStorage
    conn = MagicMock()
    conn.executemany, conn.fetch = AsyncMock(), AsyncMock(return_value=[])
    pool = MagicMock()
    pool.acquire.return_value.__aenter__ = AsyncMock(return_value=conn)
    pool.acquire.return_value.__aexit__ = AsyncMock(return_value=False)
    storage = PostgresStorage.__new__(PostgresStorage)
    storage._dsn, storage._env = "postgresql://h/db", "dev"
    storage._connected, storage._pool = True, pool
    return storage, conn


def test_postgres_round_trip_shape(expectations):
    from storage import postgres
    storage, conn = make_postgres()
    rows = run_weekly_evaluation(
        losing_storage(), make_config(expectations), MONDAY)["strategies"]
    rows[0]["n_trades"] = np.int64(60)
    assert storage.save_strategy_evaluations(rows)
    sql, params = conn.executemany.call_args[0]
    columns = [c.strip() for c in sql.split("(", 1)[1].split(")", 1)[0].split(",")]
    assert "DO NOTHING" in sql and len(columns) == len(params[0])
    ddl = postgres._DDL_STRATEGY_EVALUATIONS
    assert ddl in postgres._ALL_DDL and all(f" {c} " in ddl for c in columns)
    saved = dict(zip(columns, params[0]))
    assert saved["environment"] == "dev" and type(saved["n_trades"]) is int
    conn.fetch.return_value = [saved]
    loaded = storage.load_strategy_evaluations(weeks=2)
    assert loaded[0]["details"]["settings"]["mode"] == "shadow"
    assert conn.fetch.call_args[0][1:] == ("dev", 2)
    conn.fetch.side_effect = RuntimeError("boom")
    assert storage.load_strategy_evaluations() is None


# -- endpoint ---------------------------------------------------------------

@pytest.fixture(name="client")
def _client(monkeypatch, expectations):
    from health_server import create_app
    monkeypatch.setenv("DASHBOARD_PASSWORD", "testpass")
    storage = losing_storage()
    for week in range(2):
        run_weekly_evaluation(storage, make_config(expectations),
                              MONDAY + timedelta(weeks=week))
    app = create_app(storage_backend=storage)
    app.config["storage"] = storage
    return app.test_client()


def auth():
    return {"Authorization": "Basic "
            + base64.b64encode(b"admin:testpass").decode()}


def test_endpoint(client):
    assert client.get("/api/evaluation").status_code == 401
    assert client.post("/api/evaluation", headers=auth()).status_code == 405
    assert client.get("/api/evaluation?weeks=x", headers=auth()).status_code == 400
    data = client.get("/api/evaluation", headers=auth()).get_json()
    assert [w["iso_week"] for w in data["weeks"]] == ["2026-W28", "2026-W27"]
    assert {s["strategy_name"] for s in data["weeks"][0]["strategies"]} == set(BASE)
    client.application.config["storage"].load_strategy_evaluations = \
        lambda weeks: None
    assert client.get("/api/evaluation", headers=auth()).status_code == 500


def test_zero_limit_on_every_strategy_means_no_capital():
    """All-zero weights used to be read as "none configured": full capital."""
    import trading_engine
    config = make_config(mode="active", limits={RSI: {"max": 0.0}})
    config.STRATEGIES_ENABLED, config.STRATEGY_ALLOCATION = [RSI], {RSI: 1.0}
    with patch.object(trading_engine, "globalConfig", config), \
            patch.object(trading_engine, "storage", FakeStorage()):
        budgets = trading_engine.TradingEngine._strategy_budgets(Mock(), 1000.0)
    assert budgets == {RSI: 0.0}


def test_partial_sales_are_not_scored_as_trades():
    row = trade_row(0.3, date(2026, 6, 1))
    trim = {**row, "entry_client_order_id": trim_entry_id("MR_A-BUY-1", "o9")}
    trades = collect_trades([row, trim], MONDAY)
    assert len(trades.trades[RSI]) == 1 and not trades.excluded


def test_shipped_history_covers_the_strategies_dev_trades():
    shipped, problems = history.load_history(EvaluationSettings().history_path)
    dev = json.loads((Path(__file__).parents[1] / "config" / "dev.json").read_text())
    assert not problems and shipped.notna().all().all()
    assert set(dev["strategies"]["enabled"]) <= set(shipped)
    assert len(shipped) >= 252 and shipped.abs().max().max() < 0.25
