"""Numerical checks for app/evaluation/metrics.py (published examples, scipy)."""
import math

import numpy as np
import pytest

from evaluation import metrics as m


@pytest.fixture(name="returns")
def _returns():
    rng = np.random.default_rng(7)
    noise = rng.standard_t(5, 750) * 0.01
    return noise - noise.mean() + 0.0006  # annual Sharpe of about 0.8


def test_basic_metrics_hand_computed():
    r = [0.10, -0.05, 0.02]
    growth = 1.10 * 0.95 * 1.02
    assert m.annualised_return(r, 12) == pytest.approx(growth ** 4 - 1)
    assert m.annualised_vol(r, 12) == pytest.approx(
        np.std(r, ddof=1) * math.sqrt(12))
    assert m.sharpe(r, 12) == pytest.approx(
        np.mean(r) / np.std(r, ddof=1) * math.sqrt(12))
    assert m.sortino(r, 12) == pytest.approx(
        np.mean(r) / math.sqrt(0.05 ** 2 / 3) * math.sqrt(12))
    assert m.max_drawdown([1.0, 1.2, 0.9, 1.3, 1.17]) == pytest.approx(0.25)
    assert m.calmar(r, 12) == pytest.approx((growth ** 4 - 1) / 0.05)


def test_drawdown_counts_a_loss_on_the_first_day():
    assert m.max_drawdown(m.equity_curve([-0.2, 0.1])) == pytest.approx(0.2)


@pytest.mark.parametrize("r", [[], [0.01], [0.01] * 50, [float("nan")] * 5])
def test_degenerate_input_is_nan_not_an_error(r):
    assert math.isnan(m.sharpe(r))
    assert math.isnan(m.probabilistic_sharpe(r))
    assert math.isnan(m.deflated_sharpe(r, [0.1, 0.5]))
    assert math.isnan(m.min_track_record_length(r))
    assert all(math.isnan(x) for x in m.bootstrap_sharpe_ci(r, n=20))


def test_deflated_sharpe_paper_example():
    """Bailey & Lopez de Prado (2014): annual SR 2.5 over 1250 days (250/year),
    skew -3, kurtosis 10, 100 trials with annual SR variance 1/2:
    SR0 = 0.1132 per day and DSR = 0.9004."""
    sr0 = m.expected_max_sharpe(math.sqrt(0.5 / 250), 100)
    assert sr0 == pytest.approx(0.1132, abs=1e-4)
    dsr = m.psr_from_stats(2.5 / math.sqrt(250), sr0, 1250, -3.0, 10.0)
    assert dsr == pytest.approx(0.9004, abs=1e-4)


def test_min_track_record_paper_example():
    """Bailey & Lopez de Prado (2012): normal daily returns with annual SR 2
    need 2.73 years to show SR > 1 with 95% confidence."""
    n = m.min_trl_from_stats(2 / math.sqrt(252), 1 / math.sqrt(252))
    assert n / 252 == pytest.approx(2.73, abs=0.005)


def test_psr_matches_scipy(returns):
    stats = pytest.importorskip("scipy.stats")
    sr = returns.mean() / returns.std(ddof=1)
    variance = (1 - stats.skew(returns) * sr
                + (stats.kurtosis(returns, fisher=False) - 1) / 4 * sr ** 2)
    expected = stats.norm.cdf(
        (sr - 0.5 / math.sqrt(252)) * math.sqrt((len(returns) - 1) / variance))
    assert m.probabilistic_sharpe(returns, 0.5) == pytest.approx(expected)


def test_expected_max_matches_simulation():
    rng = np.random.default_rng(0)
    simulated = rng.standard_normal((20000, 50)).max(axis=1).mean()
    assert m.expected_max_sharpe(1.0, 50) == pytest.approx(simulated, rel=0.02)


def test_deflated_sharpe_units_and_monotonicity(returns):
    trials = np.random.default_rng(1).normal(0, 0.6, 40)
    dsr = m.deflated_sharpe(returns, trials)
    benchmark = m.expected_max_sharpe(float(np.std(trials, ddof=1)), 40)
    assert dsr == pytest.approx(m.probabilistic_sharpe(returns, benchmark))
    assert dsr < m.probabilistic_sharpe(returns)
    assert m.deflated_sharpe(returns, [1.0]) == m.probabilistic_sharpe(returns)


def test_min_track_record_is_where_psr_reaches_confidence(returns):
    n = m.min_track_record_length(returns, confidence=0.9)
    skew, kurt = m._skew_kurtosis(returns)
    sr = m.sharpe_per_period(returns)
    psr = m._NORMAL.cdf(sr * math.sqrt((n - 1) / m._psr_variance(sr, skew, kurt)))
    assert psr == pytest.approx(0.9)
    assert m.min_track_record_length(-returns) == math.inf


def test_pbo_noise_averages_half_and_real_edge_is_low():
    rng = np.random.default_rng(3)
    noise = [m.pbo_cscv(rng.normal(0, 0.01, (400, 20)), 8)["pbo"]
             for _ in range(40)]
    assert 0.35 < np.mean(noise) < 0.65
    edge = rng.normal(0, 0.01, (1000, 20))
    edge[:, 4] += 0.003
    out = m.pbo_cscv(edge)
    assert out["pbo"] < 0.01
    assert out["n_combinations"] == 252 and out["prob_oos_loss"] < 0.01


def test_pbo_matches_direct_implementation():
    rng = np.random.default_rng(5)
    x = rng.normal(0, 1, (43, 5))
    from itertools import combinations
    blocks = np.split(x[-40:], 4)
    bad = 0
    for c in combinations(range(4), 2):
        ins = np.vstack([blocks[i] for i in c])
        oos = np.vstack([blocks[i] for i in range(4) if i not in c])
        best = np.argmax(ins.mean(0) / ins.std(0))
        perf = oos.mean(0) / oos.std(0)
        bad += (perf <= perf[best]).sum() / 6 <= 0.5
    assert m.pbo_cscv(x, 4)["pbo"] == pytest.approx(bad / 6)


def test_pbo_rejects_bad_input():
    for matrix, splits in ((np.zeros((50, 1)), 10), (np.zeros((50, 3)), 5),
                           (np.zeros((6, 3)), 4)):
        with pytest.raises(ValueError):
            m.pbo_cscv(matrix, splits)
    # Trials that never trade are not "winners" and do not divide by zero.
    assert 0.0 <= m.pbo_cscv(np.zeros((50, 3)))["pbo"] <= 1.0


def test_bootstrap_ci_is_deterministic_and_close_to_asymptotic():
    r = np.random.default_rng(2).normal(0.0005, 0.01, 1500)
    lo, hi = m.bootstrap_sharpe_ci(r, n=800)
    assert (lo, hi) == m.bootstrap_sharpe_ci(r, n=800)
    assert lo < m.sharpe(r) < hi
    width = 2 * 1.96 * math.sqrt(252 / 1500)
    assert hi - lo == pytest.approx(width, rel=0.25)
    mean_lo, mean_hi = m.bootstrap_mean_ci(r, n=800)
    assert mean_lo < r.mean() < mean_hi


def test_bootstrap_widens_for_autocorrelated_returns():
    rng = np.random.default_rng(4)
    noise = rng.normal(0, 0.01, 2000)
    r = np.convolve(noise, np.ones(10) / 10, "valid")
    blocked = np.subtract(*m.bootstrap_mean_ci(r, n=400)[::-1])
    naive = np.subtract(*m.bootstrap_mean_ci(r, n=400, mean_block=1)[::-1])
    assert blocked > 1.8 * naive


def test_bootstrap_block_lengths():
    rng = np.random.default_rng(0)
    idx = m.stationary_bootstrap_indices(20000, 21, rng)
    assert idx.min() >= 0 and idx.max() < 20000
    breaks = np.sum(np.diff(idx) % 20000 != 1) + 1
    assert 20000 / breaks == pytest.approx(21, rel=0.1)
