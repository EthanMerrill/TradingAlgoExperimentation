#!/usr/bin/env python3
"""
Screen candidate leading indicators for sudden gold drops.

Event definitions (decided at the close of day t, nothing after t is used for
the feature):
* ``abs``  -- the lowest low over the next 5 trading days is >= 5% below
  today's close.
* ``vol``  -- same path low, but the threshold is 2.5x gold's trailing 20-day
  volatility scaled to 5 days (a regime-relative "sudden" drop).
* ``up``   -- the mirror image of ``abs`` (highest high >= 5% above the
  close). An indicator that lifts ``up`` as much as ``abs`` predicts
  volatility, not direction.

Every feature is converted to a point-in-time percentile versus its own
trailing 252 days, so a "top decile" trigger is tradeable without lookahead.
For each feature we report:
* AUC of the percentile vs the event (0.5 = useless, >0.5 = high value
  precedes drops, <0.5 = low value precedes drops),
* event rate when the feature is in its top / bottom decile vs base rate,
* the same lift for the ``up`` event, and stability across sub-periods.

    python app/research/gold_drop_indicators.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PANEL = os.path.join(HERE, "logs", "gold_drop_panel.csv")
HORIZON = 5


def rsi(s: pd.Series, n: int = 14) -> pd.Series:
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    g = df["gold"]
    r = np.log(g).diff()
    rv20 = r.rolling(20).std() * np.sqrt(252) * 100
    f = pd.DataFrame(index=df.index)
    # --- your idea: VIX ---
    f["vix_level"] = df["vix"]
    f["vix_chg5"] = df["vix"].diff(5)
    f["vix_vs_sma20"] = df["vix"] / df["vix"].rolling(20).mean() - 1
    f["vix_1d_jump"] = df["vix"].pct_change()
    # --- gold's own volatility ---
    f["gvz_level"] = df["gvz"]
    f["gvz_chg5"] = df["gvz"].diff(5)
    f["gvz_minus_rv20"] = df["gvz"] - rv20  # implied vs realized
    f["gold_rv20"] = rv20
    f["rv5_vs_rv60"] = r.rolling(5).std() / r.rolling(60).std()
    # --- extension / crowding ---
    f["ext_sma50"] = g / g.rolling(50).mean() - 1
    f["ext_sma200"] = g / g.rolling(200).mean() - 1
    f["rsi14"] = rsi(g)
    f["ret20"] = g.pct_change(20)
    f["ret60"] = g.pct_change(60)
    f["dist_52w_high"] = g / g.rolling(252).max() - 1
    f["vol_z20"] = (df["gold_volume"] - df["gold_volume"].rolling(20).mean()) / df[
        "gold_volume"].rolling(20).std()
    # --- macro drivers ---
    f["dxy_chg5"] = df["dxy"].pct_change(5)
    f["dxy_chg20"] = df["dxy"].pct_change(20)
    f["real10y_chg5"] = df["real_10y"].diff(5)
    f["real10y_chg20"] = df["real_10y"].diff(20)
    f["tnx_chg5"] = df["tnx"].diff(5)
    f["breakeven_chg20"] = df["breakeven_10y"].diff(20)
    f["spx_ret5"] = df["spx"].pct_change(5)
    # --- cross-asset confirmation inside metals ---
    f["gdx_gold_rel10"] = df["gdx"].pct_change(10) - g.pct_change(10)
    f["silver_gold_rel10"] = df["silver"].pct_change(10) - g.pct_change(10)
    f["copper_ret10"] = df["copper"].pct_change(10)
    return f


def build_events(df: pd.DataFrame) -> pd.DataFrame:
    g = df["gold"]
    lows = pd.concat([df["gold_low"].shift(-k) for k in range(1, HORIZON + 1)], axis=1)
    highs = pd.concat([df["gold_high"].shift(-k) for k in range(1, HORIZON + 1)], axis=1)
    fwd_low = lows.min(axis=1, skipna=False) / g - 1
    fwd_high = highs.max(axis=1, skipna=False) / g - 1
    sig5 = np.log(g).diff().rolling(20).std() * np.sqrt(HORIZON)
    ev = pd.DataFrame(index=df.index)
    ev["abs"] = (fwd_low <= -0.05).astype(float)
    ev["vol"] = (fwd_low <= -2.5 * sig5).astype(float)
    ev["up"] = (fwd_high >= 0.05).astype(float)
    ev[fwd_low.isna()] = np.nan
    ev["fwd_low"] = fwd_low
    return ev


def pit_percentile(s: pd.Series, win: int = 252) -> pd.Series:
    return s.rolling(win, min_periods=126).rank(pct=True)


def auc(x: pd.Series, y: pd.Series) -> float:
    m = x.notna() & y.notna()
    x, y = x[m], y[m]
    pos, neg = x[y == 1], x[y == 0]
    if len(pos) < 10:
        return np.nan
    ranks = x.rank()  # Mann-Whitney U via ranks (ties averaged)
    u = ranks[y == 1].sum() - len(pos) * (len(pos) + 1) / 2
    return u / (len(pos) * len(neg))


def screen(f: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    rows = []
    periods = [("2001", "2012"), ("2013", "2019"), ("2020", "2026")]
    for col in f.columns:
        p = pit_percentile(f[col])
        row = {"feature": col, "n": int(p.notna().sum())}
        for e in ("abs", "vol"):
            y = ev[e]
            m = p.notna() & y.notna()
            base = y[m].mean()
            row[f"{e}_auc"] = auc(p, y)
            row[f"{e}_top10_lift"] = y[m & (p >= 0.9)].mean() / base
            row[f"{e}_bot10_lift"] = y[m & (p <= 0.1)].mean() / base
        m = p.notna() & ev["up"].notna()
        base_up = ev["up"][m].mean()
        row["up_top10_lift"] = ev["up"][m & (p >= 0.9)].mean() / base_up
        row["up_bot10_lift"] = ev["up"][m & (p <= 0.1)].mean() / base_up
        for a, b in periods:
            sl = slice(a, b)
            row[f"vol_auc_{a[2:]}-{b[2:]}"] = auc(p[sl], ev["vol"][sl])
        rows.append(row)
    out = pd.DataFrame(rows).set_index("feature")
    out["edge"] = (out["vol_auc"] - 0.5).abs()
    return out.sort_values("edge", ascending=False)


def main() -> int:
    df = pd.read_csv(PANEL, index_col=0, parse_dates=True)
    f = build_features(df)
    ev = build_events(df)
    for e in ("abs", "vol", "up"):
        print(f"base rate {e}: {ev[e].mean():.3%}")
    res = screen(f, ev)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(res.round(3).to_string())
    out = os.path.join(HERE, "logs", "gold_drop_indicator_screen.csv")
    res.to_csv(out)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
