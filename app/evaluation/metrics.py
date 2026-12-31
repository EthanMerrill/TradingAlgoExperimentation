"""Performance and backtest-overfitting statistics (numpy/pandas/stdlib only).

Conventions
-----------
* ``returns`` are simple per-period returns (0.01 = 1%); NaN/inf are dropped.
* Sharpe ratios passed in or returned are ANNUALISED unless a name says
  ``per_period``.  The PSR/DSR formulas hold for per-period Sharpe ratios, so
  they are converted at the boundary (divide by ``sqrt(periods)``).
* Kurtosis is NON-excess (a normal distribution has 3).
* A statistic that cannot be computed (too few points, zero variance) is NaN.

References
----------
Bailey & Lopez de Prado (2012), "The Sharpe Ratio Efficient Frontier" (PSR,
minimum track record length); (2014) "The Deflated Sharpe Ratio"; Bailey,
Borwein, Lopez de Prado & Zhu (2015), "The Probability of Backtest
Overfitting" (CSCV); Politis & Romano (1994), "The Stationary Bootstrap".
"""
import math
from itertools import combinations
from statistics import NormalDist
from typing import Any, Dict, Sequence, Tuple, Union

import numpy as np
import pandas as pd

ArrayLike = Union[Sequence[float], np.ndarray, pd.Series]

EULER_GAMMA = 0.5772156649015329
NAN = float("nan")
_NORMAL = NormalDist()


def _clean(values: ArrayLike) -> np.ndarray:
    """1-D float array with non-finite entries removed."""
    arr = np.asarray(values, dtype=float).ravel()
    return arr[np.isfinite(arr)]


def _std(arr: np.ndarray, ddof: int = 1) -> float:
    """Standard deviation; 0.0 when the spread is only floating-point noise."""
    if arr.size <= ddof:
        return NAN
    std = float(arr.std(ddof=ddof))
    return 0.0 if std <= 1e-12 * max(1e-12, float(np.abs(arr).max())) else std


# ---------------------------------------------------------------------------
# Basic performance
# ---------------------------------------------------------------------------

def annualised_return(returns: ArrayLike, periods: int = 252) -> float:
    """Compound annual growth rate implied by per-period returns."""
    r = _clean(returns)
    if r.size == 0:
        return NAN
    growth = float(np.prod(1.0 + r))
    return growth ** (periods / r.size) - 1.0 if growth > 0 else -1.0


def annualised_vol(returns: ArrayLike, periods: int = 252) -> float:
    """Sample standard deviation scaled by ``sqrt(periods)``."""
    return _std(_clean(returns)) * math.sqrt(periods)


def sharpe_per_period(returns: ArrayLike) -> float:
    """Mean / sample std, not annualised (risk-free rate taken as zero)."""
    r = _clean(returns)
    std = _std(r)
    return float(r.mean()) / std if std > 0 else NAN


def sharpe(returns: ArrayLike, periods: int = 252) -> float:
    """Annualised Sharpe ratio (pass excess returns to net out a risk-free rate)."""
    return sharpe_per_period(returns) * math.sqrt(periods)


def sortino(returns: ArrayLike, periods: int = 252) -> float:
    """Annualised mean over downside deviation (target 0, all periods counted)."""
    r = _clean(returns)
    if r.size < 2:
        return NAN
    downside = math.sqrt(float(np.mean(np.minimum(r, 0.0) ** 2)))
    return float(r.mean()) / downside * math.sqrt(periods) if downside > 0 else NAN


def equity_curve(returns: ArrayLike) -> np.ndarray:
    """Compounded equity including the starting value 1.0."""
    return np.concatenate([[1.0], np.cumprod(1.0 + _clean(returns))])


def max_drawdown(equity: ArrayLike) -> float:
    """Largest peak-to-trough loss of an EQUITY curve as a positive fraction."""
    eq = _clean(equity)
    if eq.size == 0:
        return NAN
    peak = np.maximum.accumulate(eq)
    if (peak <= 0).any():
        return NAN
    return float(np.max(1.0 - eq / peak))


def calmar(returns: ArrayLike, periods: int = 252) -> float:
    """Annualised return over maximum drawdown."""
    drawdown = max_drawdown(equity_curve(returns))
    return annualised_return(returns, periods) / drawdown if drawdown > 0 else NAN


# ---------------------------------------------------------------------------
# Sharpe-ratio inference
# ---------------------------------------------------------------------------

def _skew_kurtosis(r: np.ndarray) -> Tuple[float, float]:
    """Population skewness and NON-excess kurtosis."""
    std = _std(r, ddof=0)
    if not std > 0:
        return NAN, NAN
    z = (r - r.mean()) / std
    return float(np.mean(z ** 3)), float(np.mean(z ** 4))


def _psr_variance(sr: float, skew: float, kurtosis: float) -> float:
    """Asymptotic variance of a per-period Sharpe estimate, times (n - 1)."""
    return 1.0 - skew * sr + (kurtosis - 1.0) / 4.0 * sr ** 2


def psr_from_stats(sr: float, benchmark_sr: float, n_obs: int,
                   skew: float = 0.0, kurtosis: float = 3.0) -> float:
    """PSR from summary statistics; both Sharpe ratios are PER PERIOD."""
    variance = _psr_variance(sr, skew, kurtosis)
    if n_obs < 2 or not variance > 0:
        return NAN
    return _NORMAL.cdf((sr - benchmark_sr) * math.sqrt((n_obs - 1) / variance))


def probabilistic_sharpe(returns: ArrayLike, benchmark_sr_annual: float = 0.0,
                         periods: int = 252) -> float:
    """Probability that the true Sharpe exceeds ``benchmark_sr_annual``."""
    r = _clean(returns)
    sr = sharpe_per_period(r)
    if r.size < 3 or math.isnan(sr):
        return NAN
    skew, kurtosis = _skew_kurtosis(r)
    return psr_from_stats(sr, benchmark_sr_annual / math.sqrt(periods),
                          r.size, skew, kurtosis)


def expected_max_sharpe(sharpe_std: float, n_trials: int) -> float:
    """Expected best Sharpe among ``n_trials`` skill-less trials.

    In the units of ``sharpe_std`` (the std of Sharpe ratios across trials).
    """
    if n_trials < 2:
        return 0.0
    return sharpe_std * (
        (1.0 - EULER_GAMMA) * _NORMAL.inv_cdf(1.0 - 1.0 / n_trials)
        + EULER_GAMMA * _NORMAL.inv_cdf(1.0 - 1.0 / (n_trials * math.e)))


def deflated_sharpe(returns: ArrayLike, trial_sharpes_annual: ArrayLike,
                    periods: int = 252) -> float:
    """PSR measured against the best Sharpe expected from luck alone.

    ``trial_sharpes_annual`` must hold EVERY configuration tried, including
    the selected one; leaving losers out overstates the result.  Correlated
    trials count as independent, which errs on the strict side for the count.
    With fewer than two trials this reduces to ``probabilistic_sharpe``.
    """
    trials = _clean(trial_sharpes_annual)
    spread = _std(trials) if trials.size >= 2 else 0.0
    return probabilistic_sharpe(
        returns, expected_max_sharpe(spread, trials.size), periods)


def min_trl_from_stats(sr: float, benchmark_sr: float, skew: float = 0.0,
                       kurtosis: float = 3.0, confidence: float = 0.95) -> float:
    """Minimum track record length; both Sharpe ratios are PER PERIOD."""
    if sr <= benchmark_sr:
        return math.inf
    z = _NORMAL.inv_cdf(confidence) / (sr - benchmark_sr)
    return 1.0 + _psr_variance(sr, skew, kurtosis) * z ** 2


def min_track_record_length(returns: ArrayLike,
                            benchmark_sr_annual: float = 0.0,
                            confidence: float = 0.95,
                            periods: int = 252) -> float:
    """Observations needed for PSR >= ``confidence``; inf if Sharpe <= benchmark."""
    r = _clean(returns)
    sr = sharpe_per_period(r)
    if r.size < 3 or math.isnan(sr):
        return NAN
    return min_trl_from_stats(sr, benchmark_sr_annual / math.sqrt(periods),
                              *_skew_kurtosis(r), confidence)


# ---------------------------------------------------------------------------
# Probability of backtest overfitting (CSCV)
# ---------------------------------------------------------------------------

def _sharpe_columns(count: float, total: np.ndarray,
                    total_sq: np.ndarray) -> np.ndarray:
    """Per-column Sharpe from count / sum / sum of squares (0 if flat)."""
    mean = total / count
    variance = total_sq / count - mean ** 2
    # A flat column (e.g. a trial that never traded) shows no skill.
    flat = variance <= 1e-14 * np.maximum(total_sq / count, 1e-300)
    return np.where(flat, 0.0, mean / np.sqrt(np.where(flat, 1.0, variance)))


def pbo_cscv(trial_returns_matrix: Any, n_splits: int = 10) -> Dict[str, Any]:
    """Probability of Backtest Overfitting by combinatorial cross-validation.

    ``trial_returns_matrix`` is T periods (rows, time ordered) x N trials
    (columns).  Rows are cut into ``n_splits`` (even) equal blocks; for each
    way of choosing half as in-sample, the best in-sample Sharpe is picked and
    its out-of-sample rank recorded.  PBO is the share of combinations where
    the winner lands at or below the out-of-sample median (logit <= 0).

    Rows with any NaN are dropped so all trials cover the same periods, and
    the oldest leftover rows are dropped so blocks are equal.

    Returns ``pbo``, ``logits``, ``n_combinations``, ``n_trials``, ``n_obs``,
    ``prob_oos_loss`` (winner's out-of-sample Sharpe < 0) and
    ``degradation_slope`` (OOS Sharpe regressed on IS Sharpe, winners only).
    """
    if n_splits < 2 or n_splits % 2:
        raise ValueError("n_splits must be an even number >= 2")
    matrix = np.asarray(trial_returns_matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] < 2:
        raise ValueError("need a 2-D periods x trials matrix with >= 2 trials")
    matrix = matrix[np.isfinite(matrix).all(axis=1)]
    block = matrix.shape[0] // n_splits
    if block < 2:
        raise ValueError("need at least 2 complete rows per split")
    matrix = matrix[matrix.shape[0] - block * n_splits:]
    n_trials = matrix.shape[1]

    blocks = matrix.reshape(n_splits, block, n_trials)
    sums, squares = blocks.sum(axis=1), (blocks ** 2).sum(axis=1)
    total, total_sq = sums.sum(axis=0), squares.sum(axis=0)
    half = block * n_splits / 2

    logits, is_best, oos_best = [], [], []
    for chosen in combinations(range(n_splits), n_splits // 2):
        idx = list(chosen)
        is_sum, is_sq = sums[idx].sum(axis=0), squares[idx].sum(axis=0)
        in_sample = _sharpe_columns(half, is_sum, is_sq)
        out_sample = _sharpe_columns(half, total - is_sum, total_sq - is_sq)
        best = int(np.argmax(in_sample))
        # Average rank handles ties: identical trials give omega = 0.5.
        rank = (np.sum(out_sample < out_sample[best])
                + (np.sum(out_sample == out_sample[best]) + 1) / 2.0)
        omega = rank / (n_trials + 1.0)
        logits.append(math.log(omega / (1.0 - omega)))
        is_best.append(in_sample[best])
        oos_best.append(out_sample[best])

    logit_arr, is_arr, oos_arr = map(np.asarray, (logits, is_best, oos_best))
    slope = (float(np.polyfit(is_arr, oos_arr, 1)[0])
             if _std(is_arr) > 0 else NAN)
    return {
        "pbo": float(np.mean(logit_arr <= 0.0)),
        "logits": logit_arr,
        "n_combinations": int(logit_arr.size),
        "n_trials": n_trials,
        "n_obs": int(matrix.shape[0]),
        "prob_oos_loss": float(np.mean(oos_arr < 0.0)),
        "degradation_slope": slope,
    }


# ---------------------------------------------------------------------------
# Stationary block bootstrap
# ---------------------------------------------------------------------------

def stationary_bootstrap_indices(n_obs: int, mean_block: float,
                                 rng: np.random.Generator) -> np.ndarray:
    """One resample of ``range(n_obs)``: circular blocks of geometric length."""
    new_block = rng.random(n_obs) < 1.0 / max(1.0, mean_block)
    new_block[0] = True
    starts = np.flatnonzero(new_block)
    origin = rng.integers(0, n_obs, size=starts.size)
    block_id = np.cumsum(new_block) - 1
    return (origin[block_id] + np.arange(n_obs) - starts[block_id]) % n_obs


def _bootstrap_samples(r: np.ndarray, n: int, mean_block: float, seed: int):
    # A block as long as the sample would make every resample a rotation of it.
    mean_block = min(mean_block, max(1.0, r.size / 4.0))
    rng = np.random.default_rng(seed)
    return (r[stationary_bootstrap_indices(r.size, mean_block, rng)]
            for _ in range(n))


def _percentile_ci(stats: np.ndarray, confidence: float) -> Tuple[float, float]:
    stats = stats[np.isfinite(stats)]
    if stats.size == 0:
        return NAN, NAN
    tail = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(stats, [tail, 1.0 - tail])
    return float(lo), float(hi)


def bootstrap_sharpe_ci(returns: ArrayLike, n: int = 1000,
                        mean_block: float = 21, seed: int = 0,
                        periods: int = 252, confidence: float = 0.95
                        ) -> Tuple[float, float]:
    """Percentile CI for the annualised Sharpe, keeping serial dependence."""
    r = _clean(returns)
    if r.size < 3:
        return NAN, NAN
    return _percentile_ci(np.array([
        sharpe(s, periods) for s in _bootstrap_samples(r, n, mean_block, seed)
    ]), confidence)


def bootstrap_mean_ci(returns: ArrayLike, n: int = 1000,
                      mean_block: float = 21, seed: int = 0,
                      confidence: float = 0.95) -> Tuple[float, float]:
    """Percentile CI for the mean PER-PERIOD return."""
    r = _clean(returns)
    if r.size < 3:
        return NAN, NAN
    return _percentile_ci(np.array([
        s.mean() for s in _bootstrap_samples(r, n, mean_block, seed)
    ]), confidence)
