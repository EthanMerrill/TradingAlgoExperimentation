"""Unit tests for the GARP robustness study (synthetic data, no network)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'app'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'app', 'research'))

import garp_rank_backtest as garp  # noqa: E402
import garp_robustness as study  # noqa: E402


def _market(seed: int, days: int = 400, names: int = 30):
    """Random prices with gaps, two delistings, and random signals."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=days)
    cols = [f"S{i:02d}" for i in range(names)]
    close = pd.DataFrame(50 * np.exp(np.cumsum(rng.normal(0, 0.02, (days, names)), 0)), dates, cols)
    open_ = close * (1 + rng.normal(0, 0.005, close.shape))
    close.iloc[150:, 3] = open_.iloc[150:, 3] = np.nan
    close.iloc[260:, 7] = open_.iloc[260:, 7] = np.nan
    gap = rng.random(close.shape) < 0.01
    close, open_ = close.mask(gap), open_.mask(gap)
    frames = {}
    plan = study.schedules(dates)
    weeks = pd.Series(range(days), dates).groupby(dates.to_period("W")).last()
    for i in sorted(set(plan["M"][0]) | set(weeks)):
        valid = rng.random(names) < 0.9
        growth_ok, cheap = rng.random(names) < 0.7, rng.random(names) < 0.7
        valid[3] = growth_ok[3] = cheap[3] = True
        basket = valid & growth_ok & cheap
        score = rng.integers(0, 8, names) / 4
        score[3] = 9
        status = np.where(basket, "in_basket", np.where(~valid, "no_price", np.where(
            growth_ok, "value_above_median", "growth_below_median")))
        frames[dates[i]] = pd.DataFrame({
            "valid": valid, "growth_ok": growth_ok, "value": np.where(cheap, 1.0, 3.0), "ind_med_value": 2.0,
            "in_basket": basket, "status": status, "score": score, "rank": 1.0,
            "pe": 1.0, "growth": 0.1, "ind": "20", "ind_med_growth": 0.0, "n_peers": 9.0,
            "basket_size": int(basket.sum())}, index=cols)
    return dates, open_, close, frames, plan["M"][0], [int(i) for i in weeks]


@pytest.mark.parametrize("seed,top_n,weekly", [(0, 5, True), (1, 10, True), (2, 20, False)])
def test_simulator_matches_the_original_backtest(seed, top_n, weekly):
    dates, open_, close, frames, rebal, weeks = _market(seed)
    checks = [i for i in weeks if i not in set(rebal)] if weekly else []
    spy = close["S00"].ffill()
    curve, _, _, turnover = garp.Sim(open_, close, spy, spy, 7.0).run(
        frames, [dates[i] for i in rebal], [dates[i] for i in checks], 1e5, top_n, detail=False)
    got = study.simulate(open_.to_numpy(), close.to_numpy(), close.ffill().to_numpy(),
                         study.Signal.from_frames(frames, dates, list(close.columns)),
                         rebal, checks, top_n, study.Costs(flat_bps=7.0), 1e5)
    np.testing.assert_allclose(got.returns, curve.pct_change().iloc[1:], atol=1e-10)
    assert got.data_ends >= 1       # S03 is always wanted, so it is held when its prices stop
    assert got.turnover > 0 and turnover > 0


def test_tiered_cost_rises_with_order_size_and_illiquidity():
    index = pd.bdate_range("2020-01-01", periods=1)
    dollar = pd.DataFrame([[2e9, 2e7]], index)
    costs = study.Costs.tiered(dollar, dollar * 0 + 0.02)
    assert costs.rate(0, 0, 0.0) == pytest.approx(2e-4)      # 1 bp x opening multiplier
    assert costs.rate(0, 1, 0.0) == pytest.approx(16e-4)
    assert costs.rate(0, 1, 2e5) == pytest.approx(16e-4 + 0.02 * 0.1)


def test_schedules_first_monthly_phase_is_month_end():
    dates = pd.bdate_range("2020-01-01", "2020-12-31")
    plan = study.schedules(dates)
    assert [dates[i] for i in plan["M"][0]][:3] == [
        pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-31"), pd.Timestamp("2020-02-28")]
    quarterly = [set(p) - {0} for p in plan["Q"]]
    assert set.union(*quarterly) == set(plan["M"][0]) - {0}
    assert sum(map(len, quarterly)) == len(plan["M"][0]) - 1


def _noise(columns: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0004, 0.01, 2500)
    return x[:, None] + rng.normal(0, 0.006, (2500, columns)), x


def test_max_t_finds_a_real_edge_and_not_the_best_of_noise():
    y, x = _noise(60)
    noise = study.max_t_test(y, x, draws=300)
    assert noise["p_single"].min() < 0.05 < noise["p_adjusted"].min()   # a lucky winner is not enough
    y[:, 7] += 0.25 / 252
    real = study.max_t_test(y, x, draws=300)
    assert int(np.argmin(real["p_adjusted"])) == 7 and real["p_adjusted"][7] < 0.05


def test_alpha_estimates_agree():
    y, x = _noise(3)
    alpha, _, beta = study.ols_alpha(y, x)
    one = study.nw_alpha(y[:, 1], x)
    assert one["alpha"] == pytest.approx(alpha[1] * 252)
    assert one["beta"] == pytest.approx(beta[1])


def test_walk_forward_never_uses_the_year_it_trades():
    days = pd.bdate_range("2016-07-01", "2022-12-30")
    rng = np.random.default_rng(3)
    books = pd.DataFrame(rng.normal(0.0004, 0.01, (len(days), 6)), days, list("abcdef"))
    bench, rf = pd.Series(rng.normal(0.0004, 0.01, len(days)), days), pd.Series(0.0, days)
    _, picks = study.walk_forward(books, bench, rf, "alpha_t")
    changed = books.copy()
    changed.loc["2022", "f"] += 0.05
    assert study.walk_forward(changed, bench, rf, "alpha_t")[1] == picks
    changed.loc["2021", "f"] += 0.05
    assert study.walk_forward(changed, bench, rf, "alpha_t")[1][2022] == "f"
