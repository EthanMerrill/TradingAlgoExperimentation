#!/usr/bin/env python3
"""
Can the "unstable gold" trigger make money with options? A proxy backtest.

There is no free historical options chain, but CBOE's GVZ *is* the 30-day
implied volatility of GLD options (2008+). So we price a synthetic 30-day
at-the-money GLD straddle with Black-Scholes at GVZ, and:

* ``hold5``  -- sell it back after 5 trading days, repriced at that day's GLD
  price and GVZ with 25 calendar days left (this captures vega: a vol spike
  pays even before the move);
* ``expiry`` -- hold to expiry (21 trading days), payoff |S_T - K|. This is a
  pure realized-vs-implied bet.

Returns are P&L / premium paid. Friction: ``SPREAD`` of premium per side
(GLD ATM options are liquid; ~1-2% of a straddle's value is typical).

What the proxy ignores: volatility skew (puts trade richer than calls),
GVZ being a constant-30-day blend of strikes and expiries, and early-exit
liquidity in a crash. Treat results as directional, not exact.

Compares trigger-day entries with entries on every day (the volatility risk
premium baseline) and with random entry days (placebo).

    python app/research/gold_vol_straddle_backtest.py
"""
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gold_drop_indicators import PANEL  # noqa: E402
from gold_drop_trigger import components  # noqa: E402

DTE_CAL = 30
HOLD_TD = 5
EXPIRY_TD = 21
SPREAD = 0.015  # fraction of premium lost per side
SPLIT = "2016-01-01"


def _ncdf(x):
    return 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))


def straddle(S, K, T, vol, r):
    """Black-Scholes call + put. T in years; vol, r as decimals."""
    S, K, T, vol, r = map(np.asarray, (S, K, T, vol, r))
    sq = vol * np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * vol ** 2) * T) / sq
    d2 = d1 - sq
    disc = K * np.exp(-r * T)
    call = S * _ncdf(d1) - disc * _ncdf(d2)
    put = disc * _ncdf(-d2) - S * _ncdf(-d1)
    return call + put


def trades(df: pd.DataFrame) -> pd.DataFrame:
    d = df[["gld", "gvz", "tnx"]].dropna().copy()
    S, iv, r = d["gld"], d["gvz"] / 100, d["tnx"] / 100
    T0 = DTE_CAL / 365
    prem = straddle(S, S, T0, iv, r)
    out = pd.DataFrame(index=d.index)
    out["premium_pct"] = prem / S
    # hold 5 trading days, reprice with remaining time at exit-day IV
    S5, iv5, r5 = S.shift(-HOLD_TD), iv.shift(-HOLD_TD), r.shift(-HOLD_TD)
    T5 = (DTE_CAL - 7) / 365  # 5 trading days ~ 7 calendar days
    val5 = straddle(S5, S, T5, iv5, r5)
    out["hold5"] = (val5 * (1 - SPREAD)) / (prem * (1 + SPREAD)) - 1
    # hold to expiry
    ST = S.shift(-EXPIRY_TD)
    out["expiry"] = (np.abs(ST - S) * (1 - SPREAD)) / (prem * (1 + SPREAD)) - 1
    # realized vs implied over the option's life
    lr = np.log(S).diff()
    out["rv_fwd"] = lr[::-1].rolling(EXPIRY_TD).std()[::-1].shift(-1) * np.sqrt(252)
    out["rv_over_iv"] = out["rv_fwd"] / iv
    out["iv"] = iv
    return out.dropna(subset=["hold5"])


def summarize(x: pd.DataFrame, mask: pd.Series, label: str) -> dict:
    m = mask.reindex(x.index).fillna(False).astype(bool)
    s = x[m]
    return {"rule": label, "entries": int(m.sum()),
            "avg_iv": s["iv"].mean(),
            "rv/iv": s["rv_over_iv"].median(),
            "hold5_mean": s["hold5"].mean(), "hold5_median": s["hold5"].median(),
            "hold5_win": (s["hold5"] > 0).mean(),
            "expiry_mean": s["expiry"].mean(), "expiry_win": (s["expiry"] > 0).mean()}


def non_overlapping(mask: pd.Series, gap: int) -> pd.Series:
    """Keep a signal day only if no kept entry in the prior ``gap`` days."""
    keep, last = [], -10 ** 9
    for i, v in enumerate(mask.values):
        if v and i - last >= gap:
            keep.append(True)
            last = i
        else:
            keep.append(False)
    return pd.Series(keep, index=mask.index)


def main() -> int:
    df = pd.read_csv(PANEL, index_col=0, parse_dates=True)
    x = trades(df)
    c = components(df).reindex(x.index)
    pd.set_option("display.width", 250)

    rules = {
        "every day (VRP baseline)": pd.Series(True, index=x.index),
        "EXT + >=1 confirm": c["EXT"] & (c["n_confirm"] >= 1),
        "EXT + >=2 confirm": c["EXT"] & (c["n_confirm"] >= 2),
        "EXT + >=1, GVZ NOT high": c["EXT"] & (c["n_confirm"] >= 1) & ~c["GVZ"],
        "EXT + STRESS": c["EXT"] & c["STRESS"],
        "GVZ high (any)": c["GVZ"],
    }
    for period, sl in [("2008-2015", slice(None, "2015-12-31")), ("2016-2026", slice(SPLIT, None))]:
        rows = [summarize(x.loc[sl], m.loc[sl], k) for k, m in rules.items()]
        print(f"\n=== {period}: all signal days (overlapping trades) ===")
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # Tradeable version: one straddle at a time, no overlapping 5-day holds.
    print("\n=== 2016-2026 non-overlapping hold5 trades vs random-entry placebo ===")
    xo = x.loc[SPLIT:]
    rng = np.random.default_rng(0)
    for k in ["EXT + >=1 confirm", "EXT + >=2 confirm", "EXT + >=1, GVZ NOT high", "EXT + STRESS"]:
        m = non_overlapping(rules[k].loc[xo.index].fillna(False), HOLD_TD)
        real = xo["hold5"][m]
        pl = np.array([xo["hold5"].iloc[rng.choice(len(xo), len(real), replace=False)].mean()
                       for _ in range(2000)])
        eq = (1 + 0.05 * real).prod() - 1  # risk 5% of capital per trade
        print(f"{k:28s} trades={len(real):3d} mean={real.mean():+.3f} median={real.median():+.3f} "
              f"win={np.mean(real > 0):.2f} | placebo mean {pl.mean():+.3f}, pctile {np.mean(pl < real.mean()):.1%}"
              f" | 5%/trade compounded {eq:+.1%}")
    out = os.path.join(os.path.dirname(PANEL), "gold_vol_straddle_trades.csv")
    x.join(c).to_csv(out)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
