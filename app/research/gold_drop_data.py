#!/usr/bin/env python3
"""
Fetch daily history for gold and candidate leading indicators of sudden gold
drops, align them on gold's trading days, and cache to research/logs.

Sources (no API keys):
* Yahoo Finance (yfinance): gold futures, GLD, silver, miners, VIX, gold vol
  index (GVZ), dollar index, 10y yield, S&P 500, copper.
* FRED CSV endpoint: 10y real yield (TIPS), 10y breakeven inflation, HY spread.

Read-only research: places no orders.

    python app/research/gold_drop_data.py            # writes gold_drop_panel.csv
"""
import io
import os
import sys
import urllib.request

import pandas as pd

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")

YAHOO = {
    "gold": "GC=F",
    "gld": "GLD",
    "silver": "SI=F",
    "gdx": "GDX",
    "vix": "^VIX",
    "gvz": "^GVZ",
    "dxy": "DX-Y.NYB",
    "tnx": "^TNX",
    "spx": "^GSPC",
    "copper": "HG=F",
}
FRED = {
    "real_10y": "DFII10",
    "breakeven_10y": "T10YIE",
    "hy_spread": "BAMLH0A0HYM2",
}


def fetch_yahoo(start: str) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(list(YAHOO.values()), start=start, auto_adjust=False,
                      progress=False, group_by="ticker")
    cols = {}
    for name, tkr in YAHOO.items():
        sub = raw[tkr]
        cols[name] = sub["Close"]
        if name in ("gold", "gld"):
            cols[f"{name}_high"] = sub["High"]
            cols[f"{name}_low"] = sub["Low"]
            cols[f"{name}_volume"] = sub["Volume"]
    df = pd.DataFrame(cols)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df


def fetch_fred(series: str) -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
    with urllib.request.urlopen(url, timeout=30) as resp:
        text = resp.read().decode()
    s = pd.read_csv(io.StringIO(text), index_col=0, parse_dates=True, na_values=".")
    return pd.to_numeric(s.iloc[:, 0], errors="coerce")


def build_panel(start: str = "2000-01-01") -> pd.DataFrame:
    df = fetch_yahoo(start)
    for name, sid in FRED.items():
        df[name] = fetch_fred(sid).reindex(df.index)
    df = df[df["gold"].notna()]
    # Forward-fill indicator gaps (holidays differ across venues); never gold itself.
    ind_cols = [c for c in df.columns if not c.startswith("gold")]
    df[ind_cols] = df[ind_cols].ffill(limit=5)
    return df


def main() -> int:
    os.makedirs(OUT_DIR, exist_ok=True)
    df = build_panel()
    path = os.path.join(OUT_DIR, "gold_drop_panel.csv")
    df.to_csv(path)
    print(f"wrote {path}: {len(df)} rows {df.index[0].date()} -> {df.index[-1].date()}")
    print(df.notna().sum().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
