"""Trade cleaning, daily returns and the live-vs-expected monitor."""
from datetime import date, timedelta

import numpy as np
import pytest

from evaluation import health
from evaluation.health import Expectation, LiveData, assess
from evaluation.performance import Trade, collect_trades, daily_returns
from evaluation.settings import EvaluationSettings
from evaluation_fakes import MOM, RSI, snapshot_row, trade_history, trade_row, write_expectations

SETTINGS = EvaluationSettings()
EXPECTED = Expectation(win_rate=0.6, mean_return=0.008, std_return=0.05,
                       max_drawdown=0.2)
AS_OF = date(2026, 6, 29)  # a Monday


def live(mean, n=60, **kwargs):
    trades = collect_trades(trade_history(mean, n), AS_OF).trades[RSI]
    return LiveData(trades=trades, **kwargs)


# -- cleaning ---------------------------------------------------------------

def test_broken_trades_are_counted_not_scored():
    day = date(2026, 6, 24)
    out = collect_trades([
        trade_row(0.02, day),
        trade_row(0.03, day, side="short"),
        trade_row(0.02, day, exit_price=None, realized_return=None),
        trade_row(0.02, day, exit_price=float("nan")),
        trade_row(0.02, day, exit_price_estimated=True),
        trade_row(0.02, day, exit_date=None),
        trade_row(0.02, day, realized_return=-0.4),
        trade_row(0.02, AS_OF),  # not before the cutoff: ignored entirely
    ], AS_OF)
    assert [t.ret for t in out.trades[RSI]] == pytest.approx([0.02, 0.03])
    assert out.excluded[RSI] == {"no_price": 2, "estimated_exit": 1,
                                 "no_exit_date": 1, "return_mismatch": 1}
    assert out.unpriced_exits[RSI] == [day]


def test_daily_return_is_change_in_total_pnl_over_previous_budget():
    mon = date(2026, 6, 1)
    rows = [
        snapshot_row(mon, 100, budget=10_000),
        # Position closed: unrealized turns into realized, no jump.
        snapshot_row(mon + timedelta(1), 150, budget=20_000, realized=150),
        snapshot_row(mon + timedelta(2), 50, budget=20_000, realized=150),
        snapshot_row(mon + timedelta(4), 250, budget=20_000),  # Thu missing
        snapshot_row(mon + timedelta(5), 999, budget=20_000),  # Saturday
        snapshot_row(mon + timedelta(7), 250, budget=20_000),
        snapshot_row(mon, 9_999, strategy=MOM),
    ]
    frame = daily_returns(rows, RSI, AS_OF)
    assert frame["ret"].tolist() == pytest.approx([0.005, -0.005, 0.01, 0.0])
    assert frame["single_session"].tolist() == [True, True, False, True]


def test_unpriced_close_does_not_create_a_fake_gain():
    mon = date(2026, 6, 1)
    rows = [snapshot_row(mon, -500), snapshot_row(mon + timedelta(1), 0),
            snapshot_row(mon + timedelta(2), 10)]
    frame = daily_returns(rows, RSI, AS_OF, unpriced_exits=[mon + timedelta(1)])
    assert frame.empty
    assert daily_returns([], RSI, AS_OF).empty
    assert len(daily_returns(rows, RSI, AS_OF, since=mon + timedelta(1))) == 1


# -- expectations file ------------------------------------------------------

def test_expectations_file(tmp_path):
    path = write_expectations(tmp_path / "e.json", **{
        RSI: None, MOM: {"mean_return": 1.2}, "other": {"std_return": None}})
    out, issues = health.load_expectations(path)
    assert out == {RSI: Expectation(0.6, 0.01, 0.03, 0.2)}
    assert len(issues) == 2
    assert health.load_expectations(str(tmp_path / "nope"))[0] == {}
    (tmp_path / "bad.json").write_text("[1")
    assert "unreadable" in health.load_expectations(str(tmp_path / "bad.json"))[1][0]


# -- verdicts ---------------------------------------------------------------

def test_small_sample_never_changes_capital():
    report = assess(RSI, live(-0.05, 19), EXPECTED, AS_OF, SETTINGS)
    assert (report.status, report.multiplier) == (health.INSUFFICIENT, 1.0)
    assert report.evidence > 20  # visible to the reader all the same


def test_no_expectation_or_no_trades():
    for data, expected in ((live(-0.05), None), (LiveData(), EXPECTED)):
        report = assess(RSI, data, expected, AS_OF, SETTINGS)
        assert (report.status, report.multiplier) == (health.INSUFFICIENT, 1.0)


def test_healthy_never_raises_and_degraded_respects_floor():
    good = assess(RSI, live(0.05), EXPECTED, AS_OF, SETTINGS)
    assert (good.status, good.multiplier) == (health.HEALTHY, 1.0)
    bad = assess(RSI, live(-0.04), EXPECTED, AS_OF, SETTINGS)
    assert (bad.status, bad.multiplier) == (health.DEGRADED, 0.25)
    assert bad.shrunk_return > bad.mean_return
    assert bad.win_rate_probability < 0.01


def test_research_without_an_edge_is_tested_against_zero():
    none = Expectation(0.4, -0.01, 0.05, 0.2)
    assert assess(RSI, live(0.001), none, AS_OF, SETTINGS).status == health.HEALTHY
    assert assess(RSI, live(-0.04), none, AS_OF, SETTINGS).multiplier == 0.25


def test_old_trades_leave_the_window():
    later = AS_OF + timedelta(weeks=60)
    assert assess(RSI, live(-0.04), EXPECTED, later, SETTINGS).n_trades == 0


def test_deep_drawdown_is_only_a_watch_and_ends_on_recovery():
    slump = [-0.02] * 25
    report = assess(RSI, LiveData(daily_returns=slump), EXPECTED, AS_OF, SETTINGS)
    assert (report.status, report.multiplier) == (health.WATCH, 0.75)
    recovered = LiveData(daily_returns=slump + [0.02] * 20)
    report = assess(RSI, recovered, EXPECTED, AS_OF, SETTINGS)
    assert (report.status, report.multiplier) == (health.INSUFFICIENT, 1.0)
    short = LiveData(daily_returns=[-0.05] * 15)
    assert assess(RSI, short, EXPECTED, AS_OF, SETTINGS).status == health.INSUFFICIENT


def test_binomial_tail_matches_scipy():
    stats = pytest.importorskip("scipy.stats")
    assert health.binomial_tail(6, 18, 0.7) == pytest.approx(
        stats.binom.cdf(6, 18, 0.7))


# -- error rates under a year of weekly looks -------------------------------

def _simulate(true_mean, runs=150, weeks=52, correlation=0.3):
    """Share of runs ever flagged and median trades at the first flag.

    2.5 fat-tailed (t4) trades a week with a common weekly shock.
    """
    rng = np.random.default_rng(11)
    watched, degraded = [], []
    for _ in range(runs):
        trades, first = [], {}
        for week in range(weeks):
            day = date(2026, 1, 9) + timedelta(weeks=week)
            count = int(rng.poisson(2.5))
            shocks = (np.sqrt(correlation) * rng.standard_t(4)
                      + np.sqrt(1 - correlation) * rng.standard_t(4, count))
            trades += [Trade(RSI, day, float(true_mean + 0.05 * s / np.sqrt(2)))
                       for s in shocks]
            report = assess(RSI, LiveData(trades), EXPECTED,
                            day + timedelta(3), SETTINGS)
            if report.status in (health.WATCH, health.DEGRADED):
                first.setdefault("watch", len(trades))
            if report.status == health.DEGRADED:
                degraded.append(len(trades))
                break
        if "watch" in first:
            watched.append(first["watch"])
    return len(watched) / runs, len(degraded) / runs, np.median(degraded or [0])


def test_true_edge_is_rarely_flagged():
    watched, degraded, _ = _simulate(EXPECTED.mean_return)
    assert watched <= 0.10 and degraded <= 0.03


def test_error_bound_holds_at_the_haircut_edge():
    watched, degraded, _ = _simulate(0.5 * EXPECTED.mean_return)
    assert watched <= 0.20 and degraded <= 0.05


def test_negative_edge_is_flagged_at_a_reasonable_sample():
    watched, degraded, median_trades = _simulate(-0.015)
    assert watched >= 0.85 and degraded >= 0.70
    assert median_trades <= 90
