#!/usr/bin/env python3
"""
Trade the gap between GLD implied volatility (GVZ) and a forecast of realized
volatility.

Forecast: a HAR-style regression (Corsi 2009) of the log of next-21-day
realized vol on log daily / weekly / monthly realized vol, plus log GVZ,
log VIX and the "unstable gold" trigger components. Refit every January on
all data before that year (expanding window), so every forecast is out of
sample. The first forecast year is 2012 (needs ~3.5 years of GVZ history).

Signal: gap = log(forecast RV) - log(GVZ).
    gap > 0  -> options look cheap  -> buy a delta-hedged straddle
    gap < 0  -> options look rich   -> sell a delta-hedged straddle

Trade proxy (2008+): a 30-calendar-day ATM GLD straddle priced at GVZ with
Black-Scholes, delta-hedged daily with GLD at each day's GVZ, held 21 trading
days. P&L is expressed as a fraction of the entry premium, net of an option
spread on entry/exit and a 1bp hedge cost. Delta-hedging isolates the
volatility bet from gold's direction.

    python app/research/gold_vol_gap.py
"""
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gold_drop_indicators import PANEL  # noqa: E402
from gold_drop_trigger import components  # noqa: E402

TENOR_TD = 21
DTE_CAL = 30
OPT_SPREAD = 0.015   # fraction of premium per side
HEDGE_BPS = 1.0
FIRST_OOS_YEAR = 2012


def ncdf(x):
    return 0.5 * (1 + np.vectorize(math.erf)(np.asarray(x, dtype=float) / math.sqrt(2)))


def bs_straddle(S, K, T, vol, r):
    S, K, T, vol, r = (np.asarray(a, dtype=float) for a in (S, K, T, vol, r))
    T = np.maximum(T, 1e-6)
    sq = vol * np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * vol ** 2) * T) / sq
    d2 = d1 - sq
    disc = K * np.exp(-r * T)
    nd1, nd2 = ncdf(d1), ncdf(d2)
    price = (S * nd1 - disc * nd2) + (disc * (1 - nd2) - S * (1 - nd1))
    delta = 2 * nd1 - 1
    return price, delta


def realized(lr: pd.Series, n: int) -> pd.Series:
    return lr.rolling(n).std() * np.sqrt(252)


def features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.dropna(subset=["gld", "gvz"])
    lr = np.log(d["gld"]).diff()
    pk = np.sqrt((np.log(d["gld_high"] / d["gld_low"]) ** 2) / (4 * np.log(2)))  # Parkinson daily
    X = pd.DataFrame(index=d.index)
    X["l_rv1"] = np.log(pk.rolling(1).mean() * np.sqrt(252) + 1e-4)
    X["l_rv5"] = np.log(realized(lr, 5) + 1e-4)
    X["l_rv21"] = np.log(realized(lr, 21) + 1e-4)
    X["l_rv63"] = np.log(realized(lr, 63) + 1e-4)
    X["l_gvz"] = np.log(d["gvz"] / 100)
    X["l_vix"] = np.log(d["vix"] / 100)
    c = components(df).reindex(d.index)
    for k in ["EXT", "STRESS", "RATES", "MINERS"]:
        X[k] = c[k].astype(float)
    # target: realized vol over the option's life (next 21 trading days)
    fwd = lr[::-1].rolling(TENOR_TD).std()[::-1].shift(-1) * np.sqrt(252)
    X["y"] = np.log(fwd)
    X["gvz"] = d["gvz"] / 100
    return X


def walk_forward(X: pd.DataFrame, cols) -> pd.Series:
    pred = pd.Series(np.nan, index=X.index)
    years = sorted(set(X.index.year))
    for yr in years:
        if yr < FIRST_OOS_YEAR:
            continue
        # training rows must have a fully known target before the year starts
        cutoff = pd.Timestamp(f"{yr}-01-01") - pd.tseries.offsets.BDay(TENOR_TD + 1)
        tr = X.loc[:cutoff, cols + ["y"]].dropna()
        te = X.loc[str(yr), cols].dropna()
        if len(tr) < 500 or te.empty:
            continue
        A = np.column_stack([np.ones(len(tr)), tr[cols].values])
        beta, *_ = np.linalg.lstsq(A, tr["y"].values, rcond=None)
        pred.loc[te.index] = np.column_stack([np.ones(len(te)), te.values]) @ beta
    return pred


def hedged_straddle_pnl(df: pd.DataFrame) -> pd.Series:
    """P&L / premium of a long 30d ATM straddle, delta-hedged daily, held 21 td."""
    d = df.dropna(subset=["gld", "gvz"])
    S = d["gld"].values
    iv = d["gvz"].values / 100
    r = (d["tnx"].ffill().values / 100)
    n = len(d)
    out = np.full(n, np.nan)
    days = np.arange(TENOR_TD + 1)
    T = (DTE_CAL - days * 365 / 252) / 365  # calendar time left
    for i in range(n - TENOR_TD):
        j = i + days
        K = S[i]
        price, delta = bs_straddle(S[j], K, T, iv[j], r[j])
        price[-1] = abs(S[j[-1]] - K) if T[-1] <= 1e-6 else price[-1]
        dS = np.diff(S[j])
        hedge = -(delta[:-1] * dS).sum()
        hedge_cost = (np.abs(np.diff(np.concatenate([[0], delta[:-1], [0]]))) * S[j]).sum() * HEDGE_BPS / 1e4
        prem = price[0]
        pnl = (price[-1] - prem) + hedge - hedge_cost
        out[i] = pnl / prem
    return pd.Series(out, index=d.index)


def main() -> int:
    df = pd.read_csv(PANEL, index_col=0, parse_dates=True)
    X = features(df)
    har = ["l_rv1", "l_rv5", "l_rv21", "l_rv63"]
    models = {
        "HAR": har,
        "HAR+GVZ": har + ["l_gvz"],
        "HAR+GVZ+VIX+trigger": har + ["l_gvz", "l_vix", "EXT", "STRESS", "RATES", "MINERS"],
    }
    oos = X.index.year >= FIRST_OOS_YEAR
    y = X["y"]
    l_iv = np.log(X["gvz"])
    print("=== Forecasting next-21d realized vol, out of sample 2012+ ===")
    print(f"naive 'RV = GVZ'           RMSE {np.sqrt(((y - l_iv)[oos] ** 2).mean()):.3f}")
    preds = {}
    for name, cols in models.items():
        p = walk_forward(X, cols)
        preds[name] = p
        m = oos & p.notna() & y.notna()
        rmse = np.sqrt(((y - p)[m] ** 2).mean())
        gap, actual_gap = (p - l_iv)[m], (y - l_iv)[m]
        ic = gap.rank().corr(actual_gap.rank())  # Spearman
        print(f"{name:26s} RMSE {rmse:.3f}  | gap IC vs realized-minus-implied {ic:+.3f}")

    print("\nmedian realized/implied (2012+): %.3f" % np.exp((y - l_iv)[oos].median()))

    pnl = hedged_straddle_pnl(df).reindex(X.index)
    X["pnl_long"] = pnl
    best = "HAR+GVZ+VIX+trigger"
    X["gap"] = preds[best] - l_iv
    X["gap_har"] = preds["HAR"] - l_iv
    T = X[oos & X["gap"].notna() & X["pnl_long"].notna()].copy()

    print(f"\n=== Delta-hedged LONG straddle P&L / premium by gap quintile ({best}) ===")
    for per, sl in [("2012-2019", slice("2012", "2019")), ("2020-2026", slice("2020", None))]:
        t = T.loc[sl]
        q = pd.qcut(t["gap"], 5, labels=[f"Q{i}" for i in range(1, 6)])
        g = t.groupby(q, observed=True).agg(n=("pnl_long", "size"), gap=("gap", "mean"),
                                            mean=("pnl_long", "mean"), median=("pnl_long", "median"),
                                            win=("pnl_long", lambda s: (s > 0).mean()))
        print(f"-- {per} (Q1 = options richest vs forecast, Q5 = cheapest)")
        print(g.to_string(float_format=lambda v: f"{v:+.3f}"))

    # Net of spread: trade only extremes, one new 21-day trade every 21 days (no overlap)
    print("\n=== Non-overlapping monthly trades, net of option spread both ways ===")
    for name, col in [("full model", "gap"), ("HAR only", "gap_har")]:
        for thr in (0.0, 0.10):
            rows = []
            idx = T.index[::TENOR_TD]
            for dt in idx:
                g, p = T.at[dt, col], T.at[dt, "pnl_long"]
                if abs(g) < thr:
                    continue
                side = 1 if g > 0 else -1
                rows.append(side * p - 2 * OPT_SPREAD)
            r = pd.Series(rows)
            always_short = -T.loc[idx, "pnl_long"] - 2 * OPT_SPREAD
            print(f"{name:10s} |gap|>={thr:.2f}: trades={len(r):3d} mean={r.mean():+.3f} "
                  f"median={r.median():+.3f} win={(r > 0).mean():.2f} worst={r.min():+.2f} "
                  f"| always-short mean={always_short.mean():+.3f} worst={always_short.min():+.2f}")

    out = os.path.join(os.path.dirname(PANEL), "gold_vol_gap.csv")
    T.to_csv(out)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
