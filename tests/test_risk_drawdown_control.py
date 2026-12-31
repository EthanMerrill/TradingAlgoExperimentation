"""Graduated, self-recovering drawdown control (execution/drawdown.py, risk.py)."""
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import pytest

import risk
from execution.drawdown import (DrawdownPolicy, evaluate_drawdown,
                                exposure_for_drawdown)
from risk import RiskGuard

POLICY = DrawdownPolicy(soft=0.08, hard=0.15, floor=0.25,
                        cooloff_sessions=5, window_sessions=60)


def weekday(d):
    return d.weekday() < 5


def series(values, start=date(2026, 1, 5)):
    """One observation per weekday."""
    out, day = [], start
    for v in values:
        while not weekday(day):
            day += timedelta(days=1)
        out.append((day, float(v)))
        day += timedelta(days=1)
    return out


def run(values, policy=POLICY):
    return evaluate_drawdown(series(values), policy, weekday)


@pytest.mark.parametrize("dd,expected", [
    (0.0, 1.0), (0.08, 1.0), (0.115, 0.625), (0.15, 0.25), (0.5, 0.25)])
def test_exposure_curve(dd, expected):
    assert exposure_for_drawdown(dd, POLICY) == pytest.approx(expected)


def test_no_drawdown_is_full_size():
    status = run([100, 101, 102])
    assert status.multiplier == 1.0 and not status.halted


def test_hard_breach_halts_then_resumes_at_floor():
    flat_after_breach = [100, 84] + [84] * 5
    assert run([100, 84]).sessions_remaining == 6
    assert run(flat_after_breach).halted
    assert run(flat_after_breach).sessions_remaining == 1
    resumed = run(flat_after_breach + [84])
    assert not resumed.halted
    assert resumed.multiplier == POLICY.floor


def test_all_cash_account_returns_to_full_size_once_high_leaves_window():
    assert run([100] + [84] * 59).multiplier == POLICY.floor
    assert run([100] + [84] * 60).multiplier == 1.0


def test_second_fall_from_the_resume_level_halts_again():
    resumed = [100, 84] + [84] * 6
    assert not run(resumed + [75]).halted         # -11% from 84
    assert run(resumed + [71]).halted             # -15.5% from 84


def test_weekend_does_not_count_towards_cooloff():
    friday = date(2026, 1, 9)
    hist = [(date(2026, 1, 8), 100.0), (friday, 84.0),
            (friday + timedelta(days=2), 84.0)]
    assert evaluate_drawdown(hist, POLICY, weekday).sessions_remaining == 6


@pytest.mark.parametrize("kw", [
    {"soft": 0.2}, {"floor": 0.0}, {"floor": 1.5}, {"window_sessions": 0}])
def test_invalid_policy_rejected(kw):
    base = dict(soft=0.08, hard=0.15, floor=0.25, cooloff_sessions=5,
                window_sessions=60)
    with pytest.raises(ValueError):
        DrawdownPolicy(**{**base, **kw})


# -- RiskGuard ---------------------------------------------------------------

TODAY = date(2026, 6, 30)


@pytest.fixture(autouse=True)
def _calendar(monkeypatch):
    monkeypatch.delenv("TRADING_HALTED", raising=False)
    real = risk.to_eastern
    monkeypatch.setattr(risk, "get_session", lambda d: weekday(d) or None)
    monkeypatch.setattr(risk, "to_eastern", lambda dt=None: real(
        dt or datetime(2026, 6, 30, 11, 0)))


def cfg(**kw):
    base = dict(MAX_DAILY_LOSS_PCT=0.03, MAX_DRAWDOWN_HALT_PCT=0.15,
                TRADING_HALTED=False, DRAWDOWN_SELF_RECOVERY=True,
                DRAWDOWN_COOLOFF_SESSIONS=5)
    return SimpleNamespace(**{**base, **kw})


def rows(*pairs):
    """(days ago, equity) -> metadata rows, newest first like the store."""
    return [{"timestamp": f"{TODAY - timedelta(days=ago):%Y%m%d}_150000",
             "metadata": {"portfolio_value": eq}}
            for ago, eq in sorted(pairs)]


def guard(equity, history, config=None, last=None):
    info = {"equity": equity, "last_equity": last or equity}
    return RiskGuard(config or cfg(), lambda: info, lambda **kw: history)


def test_default_halt_is_permanent_and_unscaled():
    g = guard(6886.0, rows((200, 8246.0), (100, 6886.0)),
              cfg(DRAWDOWN_SELF_RECOVERY=False))
    assert "max drawdown halt" in g.entry_block_reason()
    assert g.exposure_multiplier() == 1.0


def test_self_recovery_unblocks_all_cash_account():
    """dev, 2026-12: high $8,246, all cash at $6,886, blocked for good."""
    g = guard(6886.0, rows((40, 8246.0), (30, 6886.0), (1, 6886.0)))
    assert g.entry_block_reason() is None
    assert g.exposure_multiplier() == 0.25


def test_recent_breach_still_blocks_with_reason_and_floor():
    g = guard(6886.0, rows((10, 8246.0), (1, 6886.0)))
    assert "resume" in g.entry_block_reason()
    assert g.exposure_multiplier() == 0.25
    assert g.state["halt_sessions_remaining"] == 5


def test_daily_loss_still_blocks_and_multiplier_is_measured():
    g = guard(9000.0, rows((3, 10000.0)), last=9900.0)
    assert "daily loss" in g.entry_block_reason()
    assert 0.25 < g.exposure_multiplier() < 1.0
    assert g.exposure_known


def test_manual_halt_wins(monkeypatch):
    monkeypatch.setenv("TRADING_HALTED", "1")
    assert "manual halt" in guard(100.0, rows((1, 100.0))).entry_block_reason()


def test_undated_history_fails_closed():
    g = guard(100.0, [{"metadata": {"portfolio_value": 100.0}}])
    assert "failing closed" in g.entry_block_reason()
    assert g.exposure_multiplier() == 0.25
    assert not g.exposure_known


def test_bad_policy_fails_closed():
    g = guard(100.0, rows((1, 100.0)), cfg(DRAWDOWN_SOFT_LIMIT_PCT=0.5))
    assert "failing closed" in g.entry_block_reason()


@pytest.mark.parametrize("recovery", [True, False])
def test_history_that_disappears_fails_closed(recovery):
    """The store returns [] when a query fails; that skipped the check."""
    history = rows((1, 100.0))
    g = RiskGuard(cfg(DRAWDOWN_SELF_RECOVERY=recovery),
                  lambda: {"equity": 80.0, "last_equity": 80.0},
                  lambda **kw: list(history), ttl=0)
    assert "drawdown" in g.entry_block_reason()
    history.clear()
    assert "failing closed" in g.entry_block_reason()
