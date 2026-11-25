#!/usr/bin/env python3
"""
Combined gold-drop trigger, tested out of sample.

Components (all point-in-time percentiles vs trailing 252 days; thresholds
fixed in advance from the single-indicator screen, NOT optimized here):

* EXT    gold extended:   ext_sma50 or ret60 in its top 20%
* STRESS equity stress:   VIX >= 20% above its 20-day SMA, or vix_chg5 top 10%
* RATES  macro headwind:  breakeven_chg20 bottom 10% or real10y_chg5 top 10%
                          (FRED series lagged 1 day for publication delay)
* MINERS miners lagging:  gdx_gold_rel10 bottom 20%
* GVZ    gold vol bid:    gvz_level top 20%

Trigger = EXT and at least ``k`` of the four confirmations.

Evaluation:
1. Event odds (5%+ drop vs 5%+ rally in next 5 days) for each k, split into
   2001-2015 (the period the thresholds were eyeballed on, roughly) and
   2016-2026 (out of sample).
2. Overlay: hold gold, go flat (or short) for HOLD days after a trigger.
   Compared with buy-and-hold and with random flat periods of the same total
   length (placebo percentile).

    python app/research/gold_drop_trigger.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gold_drop_indicators import PANEL, build_events, build_features, pit_percentile  # noqa: E402

HOLD = 5
SPLIT = "2016-01-01"
COST_BPS = 5  # per side, on each switch


def components(df: pd.DataFrame) -> pd.DataFrame:
    f = build_features(df)
    f["breakeven_chg20"] = f["breakeven_chg20"].shift(1)
    f["real10y_chg5"] = f["real10y_chg5"].shift(1)
    p = {c: pit_percentile(f[c]) for c in
         ["ext_sma50", "ret60", "vix_chg5", "breakeven_chg20", "real10y_chg5",
          "gdx_gold_rel10", "gvz_level"]}
    c = pd.DataFrame(index=df.index)
    c["EXT"] = (p["ext_sma50"] >= 0.8) | (p["ret60"] >= 0.8)
    c["STRESS"] = (f["vix_vs_sma20"] >= 0.2) | (p["vix_chg5"] >= 0.9)
    c["RATES"] = (p["breakeven_chg20"] <= 0.1) | (p["real10y_chg5"] >= 0.9)
    c["MINERS"] = p["gdx_gold_rel10"] <= 0.2
    c["GVZ"] = p["gvz_level"] >= 0.8
    c["n_confirm"] = c[["STRESS", "RATES", "MINERS", "GVZ"]].sum(axis=1)
    return c


def episodes(mask: pd.Series, gap: int = 10) -> int:
    m = mask.fillna(False).astype(bool)
    return int((m & ~m.shift(1, fill_value=False).rolling(gap, min_periods=1).max().astype(bool)).sum())


def odds_table(c: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    rows = []
    valid = ev["abs"].notna()
    for label, sl in [("2001-2015", slice(None, "2015-12-31")), ("2016-2026", slice(SPLIT, None))]:
        cs, es, vs = c.loc[sl], ev.loc[sl], valid.loc[sl]
        rules = {"baseline": pd.Series(True, index=cs.index),
                 "EXT only": cs["EXT"]}
        for k in (1, 2, 3):
            rules[f"EXT + >={k} confirm"] = cs["EXT"] & (cs["n_confirm"] >= k)
        rules[">=2 confirm, no EXT"] = ~cs["EXT"] & (cs["n_confirm"] >= 2)
        for name, m in rules.items():
            m = m & vs
            rows.append({
                "period": label, "rule": name, "days": int(m.sum()),
                "signal_episodes": episodes(m),
                "P_drop5": es["abs"][m].mean(), "P_up5": es["up"][m].mean(),
                "drops_caught": episodes(m & (es["abs"] == 1)),
                "drop_episodes_total": episodes(es["abs"] == 1),
                "avg_fwd_low": es["fwd_low"][m].mean(),
            })
    t = pd.DataFrame(rows)
    t["skew"] = t["P_drop5"] / t["P_up5"]
    return t


def overlay(ret: pd.Series, trig: pd.Series, short: bool, lag: int) -> pd.Series:
    """Exposure 1 normally; 0 (or -1) for HOLD days after a trigger.

    Trigger at close t -> exposure changes from return t+lag onward.
    """
    off = trig.astype(float).rolling(HOLD, min_periods=1).max().shift(lag).fillna(0)
    expo = 1 - off * (2 if short else 1)
    cost = expo.diff().abs().fillna(0) * COST_BPS / 1e4
    return expo * ret - cost


def stats(r: pd.Series) -> dict:
    r = r.dropna()
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    return {"cagr": eq.iloc[-1] ** (1 / yrs) - 1,
            "vol": r.std() * np.sqrt(252),
            "sharpe": r.mean() / r.std() * np.sqrt(252),
            "maxdd": (eq / eq.cummax() - 1).min(),
            "worst5d": r.rolling(5).sum().min()}


def placebo(ret: pd.Series, n_off_days: float, n_runs: int, seed: int = 0) -> np.ndarray:
    """Sharpe of random flat blocks of HOLD days covering the same fraction of time."""
    rng = np.random.default_rng(seed)
    n = len(ret)
    n_blocks = max(1, int(round(n_off_days / HOLD)))
    out = []
    for _ in range(n_runs):
        starts = rng.choice(n, n_blocks, replace=False)
        trig = pd.Series(0.0, index=ret.index)
        trig.iloc[starts] = 1
        out.append(stats(overlay(ret, trig.astype(bool), short=False, lag=1))["sharpe"])
    return np.array(out)


def main() -> int:
    df = pd.read_csv(PANEL, index_col=0, parse_dates=True)
    c = components(df)
    ev = build_events(df)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)

    print("=== Event odds by rule (5-day horizon) ===")
    t = odds_table(c, ev)
    print(t.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    ret = df["gold"].pct_change()
    print("\n=== Overlay on gold futures (out of sample 2016+) ===")
    oos = slice(SPLIT, None)
    r_oos = ret.loc[oos]
    rows = {"buy&hold": stats(r_oos)}
    for k in (1, 2):
        trig = (c["EXT"] & (c["n_confirm"] >= k)).loc[oos]
        for lag in (1, 2):
            for short in (False, True):
                name = f"EXT+>={k} {'short' if short else 'flat'} lag{lag}"
                rows[name] = stats(overlay(r_oos, trig, short, lag))
                rows[name]["pct_time_off"] = trig.astype(float).rolling(HOLD, min_periods=1).max().mean()
    st = pd.DataFrame(rows).T
    print(st.to_string(float_format=lambda x: f"{x:.3f}"))

    for k in (1, 2):
        trig = (c["EXT"] & (c["n_confirm"] >= k)).loc[oos]
        off_days = trig.astype(float).rolling(HOLD, min_periods=1).max().sum()
        real = stats(overlay(r_oos, trig, short=False, lag=1))["sharpe"]
        pl = placebo(r_oos, off_days, 500, seed=k)
        print(f"EXT+>={k} flat lag1 sharpe {real:.3f} | placebo median {np.median(pl):.3f}, "
              f"percentile {np.mean(pl < real):.1%}")

    out = os.path.join(os.path.dirname(PANEL), "gold_drop_trigger_odds.csv")
    t.to_csv(out, index=False)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
