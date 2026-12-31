"""Daily strategy returns for the allocation rules: backtest first, then live."""
from typing import Dict, List, Mapping, Tuple

import pandas as pd

from quant.allocation import shrunk_sharpe


def load_history(path: str) -> Tuple[pd.DataFrame, List[str]]:
    """Backtest returns above cash (``date`` column plus one per strategy).

    Written from ``strategy_lab.py`` output. Problems are returned, never raised.
    """
    try:
        table = pd.read_csv(path, index_col="date", parse_dates=["date"]).astype(float)
    except FileNotFoundError:
        return pd.DataFrame(), []  # optional: only live returns are used then
    except (OSError, ValueError) as exc:
        return pd.DataFrame(), [f"strategy history file unreadable: {exc}"]
    if not table.index.is_monotonic_increasing or table.index.has_duplicates:
        return pd.DataFrame(), ["strategy history dates must be unique and ascending"]
    return table, []


def spliced_returns(live: Mapping[str, pd.Series], history: pd.DataFrame) -> pd.DataFrame:
    """Live daily returns per strategy, preceded by backtest returns.

    Backtest rows are used only before a strategy's first live return, so real
    results replace modelled ones and the two never overlap.
    """
    columns: Dict[str, pd.Series] = {}
    for name, series in live.items():
        real = series.dropna()
        real.index = pd.to_datetime(real.index)
        if name in history:
            past = history[name].dropna()
            if len(real):
                past = past[past.index < real.index[0]]
            real = pd.concat([past, real])
        columns[name] = real.astype(float)
    return pd.DataFrame(columns).sort_index()


def scores(returns: pd.DataFrame, days: int = 252) -> Dict[str, float]:
    """Risk-adjusted score per strategy: last year's Sharpe, pulled to the average.

    A record too short to judge scores close to the average of all strategies.
    """
    recent = returns.dropna(how="all").iloc[-days:]
    if recent.empty:
        return {}
    return {str(k): round(float(v), 3) for k, v in shrunk_sharpe(recent).items()}
