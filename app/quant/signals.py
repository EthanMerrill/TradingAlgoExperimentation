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
