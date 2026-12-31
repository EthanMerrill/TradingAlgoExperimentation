"""Pure signal functions on wide (date x symbol) daily price tables.

Every value at row ``d`` uses data up to and including the close of ``d``.
"""
import numpy as np
import pandas as pd

TRADING_DAYS = 252


def daily_returns(close: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns without filling gaps."""
    return close.pct_change(fill_method=None)


def realized_vol(close: pd.DataFrame, days: int = 63) -> pd.DataFrame:
    """Annualized standard deviation of daily returns over ``days``."""
    return daily_returns(close).rolling(days, min_periods=int(days * 0.8)).std() * np.sqrt(TRADING_DAYS)


def sma(close: pd.DataFrame, days: int) -> pd.DataFrame:
    """Simple moving average; NaN until the window is full."""
    return close.rolling(days, min_periods=days).mean()


def momentum(close: pd.DataFrame, lookback: int = 252, skip: int = 21) -> pd.DataFrame:
    """Total return from ``lookback`` to ``skip`` days ago (12-1 by default).

    Jegadeesh and Titman (1993); the last month is skipped because very recent
    returns tend to reverse.
    """
    return close.shift(skip) / close.shift(lookback) - 1.0


def risk_adjusted_momentum(close: pd.DataFrame, lookback: int = 252,
                           skip: int = 21) -> pd.DataFrame:
    """12-1 momentum divided by the volatility of the same window."""
    window = lookback - skip
    vol = daily_returns(close).rolling(window, min_periods=int(window * 0.9)).std().shift(skip)
    return momentum(close, lookback, skip) / (vol * np.sqrt(window)).where(vol > 0)


def rsi(close: pd.DataFrame, period: int = 2) -> pd.DataFrame:
    """Wilder's RSI for every column."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    total = gain + loss
    # A flat window has no gains or losses: neutral, not overbought.
    return (100.0 * gain / total.where(total > 0)).where(total != 0, 50.0).where(total.notna())


def nearness_to_high(close: pd.DataFrame, days: int = 252) -> pd.DataFrame:
    """Price over its highest close of the last ``days``."""
    return close / close.rolling(days, min_periods=days).max()


def rolling_beta(close: pd.DataFrame, market: pd.Series, days: int = 252) -> pd.DataFrame:
    """Beta of every column to ``market`` over ``days`` daily returns."""
    r = daily_returns(close)
    m = market.pct_change(fill_method=None)
    need = int(days * 0.9)
    joint = r.mul(m, axis=0).rolling(days, min_periods=need).mean()
    mean = r.rolling(days, min_periods=need).mean().mul(m.rolling(days, min_periods=need).mean(), axis=0)
    return (joint - mean).div(m.rolling(days, min_periods=need).var(ddof=0), axis=0)


def residual_momentum(close: pd.DataFrame, market: pd.Series, lookback: int = 252,
                      skip: int = 21) -> pd.DataFrame:
    """12-1 momentum of the part of returns the market does not explain, over its volatility."""
    r = daily_returns(close)
    # Yesterday's beta, so a day's own return does not set its hedge.
    beta = rolling_beta(close, market, lookback).shift(1)
    beta = beta.where(beta.notna(), 1.0)
    rest = r - beta.mul(market.pct_change(fill_method=None), axis=0)
    window = lookback - skip
    need = int(window * 0.9)
    spread = rest.rolling(window, min_periods=need).std()
    return (rest.rolling(window, min_periods=need).mean() / spread.where(spread > 0)).shift(skip)


def trend_quality(close: pd.DataFrame, days: int = 90) -> pd.DataFrame:
    """Annualized slope of log price on time, times the fit's R squared."""
    y = np.log(close.where(close > 0))
    t = pd.Series(np.arange(len(close), dtype=float), index=close.index)
    t_var = (days ** 2 - 1) / 12.0
    mean = y.rolling(days, min_periods=days).mean()
    t_mean = t.rolling(days, min_periods=days).mean()
    cov = y.mul(t, axis=0).rolling(days, min_periods=days).mean() - mean.mul(t_mean, axis=0)
    slope = cov / t_var
    total = y.rolling(days, min_periods=days).var(ddof=0)
    fit = (slope ** 2 * t_var / total.where(total > 1e-12)).clip(0.0, 1.0)
    return (np.exp(slope * TRADING_DAYS) - 1.0) * fit


def max_daily_return(close: pd.DataFrame, days: int = 21) -> pd.DataFrame:
    """Largest one-day gain of the last ``days`` (lottery-like stocks score high)."""
    return daily_returns(close).rolling(days, min_periods=int(days * 0.8)).max()


def overnight_momentum(open_: pd.DataFrame, close: pd.DataFrame, lookback: int = 252,
                       skip: int = 21) -> pd.DataFrame:
    """Sum of close-to-open log returns over the 12-1 window."""
    gap = np.log((open_ / close.shift(1)).where(lambda x: x > 0))
    window = lookback - skip
    return gap.rolling(window, min_periods=int(window * 0.9)).sum().shift(skip)
