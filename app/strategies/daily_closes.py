"""Batched daily closes for strategies that rank or weight many symbols."""
import logging
import re
import time
from datetime import datetime
from typing import Any, List

import pandas as pd
from alpaca.data.enums import Adjustment
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

logger = logging.getLogger(__name__)

_MAX_ATTEMPTS = 3


def fetch_daily_closes(data_provider: Any, symbols: List[str], start: datetime,
                       end: datetime, chunk: int = 200, owner: str = "strategy") -> pd.DataFrame:
    """Wide all-adjusted daily closes (ET date x symbol).

    Raises ``RuntimeError`` when a batch cannot be fetched: acting on a
    partial universe would sell holdings that are merely missing.
    """
    frames = []
    for i in range(0, len(symbols), chunk):
        batch = list(symbols[i:i + chunk])
        attempt = 0
        while batch and attempt < _MAX_ATTEMPTS:
            try:
                df = data_provider.historical_client.get_stock_bars(StockBarsRequest(
                    symbol_or_symbols=batch, timeframe=TimeFrame.Day,
                    start=start, end=end, adjustment=Adjustment.ALL)).df
                if df is not None and not df.empty:
                    frames.append(df.reset_index())
                break
            except Exception as e:  # pylint: disable=broad-exception-caught
                # One unknown ticker rejects the whole request: drop it.
                bad = re.search(r"invalid symbol: ([^\"']+)", str(e))
                if bad and bad.group(1) in batch:
                    batch.remove(bad.group(1))
                    continue
                attempt += 1
                logger.warning("%s: bar batch %d attempt %d failed: %s",
                               owner, i // chunk, attempt, e)
                time.sleep(2 * attempt)
        if batch and attempt >= _MAX_ATTEMPTS:
            raise RuntimeError(f"{owner}: could not fetch bars for batch {i // chunk}")
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames)
    df["date"] = (pd.to_datetime(df["timestamp"], utc=True)
                  .dt.tz_convert("US/Eastern").dt.tz_localize(None).dt.normalize())
    return df.pivot_table(index="date", columns="symbol", values="close").sort_index()
