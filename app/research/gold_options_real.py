#!/usr/bin/env python3
"""
Real GLD option prices (Alpaca, 2024+): check the GVZ/Black-Scholes proxy and
rerun the delta-hedged straddle / volatility-gap test on traded prices.

For every trading day t:
* expiry = the Friday 27-33 calendar days out (Thursday if Friday has no
  data, e.g. Good Friday), strike = GLD close rounded to $1;
* entry price = call close + put close on day t (daily bar close = last
  trade; stale prints are dropped if the contract did not trade that day);
* the straddle is held to expiry and delta-hedged daily with GLD, using
  Black-Scholes delta at that day's implied vol (inverted from the straddle
  price; carried forward on days a leg did not trade);
* expiry value = |GLD close on expiry day - K|.

Friction: OPT_SPREAD of the premium per side (bars carry no bid/ask) and a
1bp hedge cost. Reads GLD/GVZ/rates from gold_drop_panel.csv and caches the
option bars to research/logs/gld_option_bars.csv. Uses the dev paper
account's keys for market data only; places no orders.

    python app/research/gold_options_real.py            # fetch (cached) + report
"""
import math
import os
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "logs")
PANEL = os.path.join(LOGS, "gold_drop_panel.csv")
BARS = os.path.join(LOGS, "gld_option_bars.csv")
START = "2024-02-01"
OPT_SPREAD = 0.015
HEDGE_BPS = 1.0


def occ(expiry: pd.Timestamp, cp: str, strike: float) -> str:
    return f"GLD{expiry:%y%m%d}{cp}{int(round(strike * 1000)):08d}"


def plan_entries(gld: pd.Series) -> pd.DataFrame:
    last_ok = gld.index[-1] - pd.Timedelta(days=34)
    rows = []
    for t, s in gld.loc[START:last_ok].items():
        fri = t + pd.Timedelta(days=(4 - t.weekday()) % 7)
        exp = next(fri + pd.Timedelta(weeks=w) for w in range(8)
                   if 27 <= (fri + pd.Timedelta(weeks=w) - t).days <= 33)
        rows.append({"date": t, "expiry": exp, "strike": float(round(s))})
    return pd.DataFrame(rows)


def symbols_for(plan: pd.DataFrame) -> list:
    syms = set()
    for _, r in plan.iterrows():
        for exp in (r.expiry, r.expiry - pd.Timedelta(days=1)):
            for cp in "CP":
                syms.add(occ(exp, cp, r.strike))
    return sorted(syms)


def fetch_bars(symbols: list) -> pd.DataFrame:
    from dotenv import load_dotenv
    from alpaca.data.historical.option import OptionHistoricalDataClient
    from alpaca.data.requests import OptionBarsRequest
    from alpaca.data.timeframe import TimeFrame

    load_dotenv(os.path.join(HERE, "..", "..", ".env"))
    cl = OptionHistoricalDataClient(os.environ["ALPACA_DEV_PAPER_KEY"],
                                    os.environ["ALPACA_DEV_PAPER_SECRET"])
    have = pd.read_csv(BARS) if os.path.exists(BARS) else pd.DataFrame(columns=["symbol"])
    todo = [s for s in symbols if s not in set(have["symbol"])]
    frames = [have]
    for i in range(0, len(todo), 100):
        chunk = todo[i:i + 100]
        req = OptionBarsRequest(symbol_or_symbols=chunk, timeframe=TimeFrame.Day,
                                start=datetime(2024, 1, 1), end=datetime.now() - timedelta(minutes=20))
        df = cl.get_option_bars(req).df
        if len(df):
            df = df.reset_index()
            df["date"] = pd.to_datetime(df["timestamp"]).dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
            frames.append(df[["symbol", "date", "close", "volume", "trade_count", "vwap"]])
        # mark symbols with no data so they are not refetched
        missing = set(chunk) - set(df["symbol"]) if len(df) else set(chunk)
        frames.append(pd.DataFrame({"symbol": sorted(missing)}))
        print(f"fetched {min(i + 100, len(todo))}/{len(todo)}", flush=True)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(BARS, index=False)
    return out


# ---------------- pricing ----------------
def ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs_straddle(S, K, T, vol, r):
    if T <= 0:
        return abs(S - K), (1.0 if S > K else -1.0)
    sq = vol * math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * vol * vol) * T) / sq
    d2 = d1 - sq
    disc = K * math.exp(-r * T)
    n1, n2 = ncdf(d1), ncdf(d2)
    return (S * n1 - disc * n2) + (disc * (1 - n2) - S * (1 - n1)), 2 * n1 - 1


def implied_vol(price, S, K, T, r):
    lo, hi = 0.01, 3.0
    intrinsic = abs(S - K)
    if not np.isfinite(price) or price <= intrinsic or T <= 0:
        return np.nan
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if bs_straddle(S, K, T, mid, r)[0] > price:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def run(panel: pd.DataFrame, plan: pd.DataFrame, bars: pd.DataFrame) -> pd.DataFrame:
    px = bars.dropna(subset=["close"]).pivot_table(index="date", columns="symbol", values="close")
    gld, rate, gvz = panel["gld"], panel["tnx"].ffill() / 100, panel["gvz"] / 100
    days = gld.index
    res = []
    for _, e in plan.iterrows():
        t, K = e.date, e.strike
        exp = next((x for x in (e.expiry, e.expiry - pd.Timedelta(days=1))
                    if occ(x, "C", K) in px.columns and occ(x, "P", K) in px.columns), None)
        if exp is None or t not in px.index:
            continue
        c, p = px[occ(exp, "C", K)], px[occ(exp, "P", K)]
        if not (np.isfinite(c.get(t, np.nan)) and np.isfinite(p.get(t, np.nan))):
            continue
        life = days[(days >= t) & (days <= exp)]
        if life[-1] != exp and life[-1] < exp - pd.Timedelta(days=1):
            continue
        S0 = gld[t]
        T0 = (exp - t).days / 365
        prem = c[t] + p[t]
        iv0 = implied_vol(prem, S0, K, T0, rate[t])
        if not np.isfinite(iv0):
            continue
        iv, hedge, cost, delta_prev = iv0, 0.0, 0.0, 0.0
        for a, b in zip(life[:-1], life[1:]):
            Ta = (exp - a).days / 365
            ca, pa = c.get(a, np.nan), p.get(a, np.nan)
            if np.isfinite(ca) and np.isfinite(pa):
                v = implied_vol(ca + pa, gld[a], K, Ta, rate[a])
                iv = v if np.isfinite(v) else iv
            _, d = bs_straddle(gld[a], K, Ta, iv, rate[a])
            hedge -= d * (gld[b] - gld[a])
            cost += abs(d - delta_prev) * gld[a] * HEDGE_BPS / 1e4
            delta_prev = d
        cost += abs(delta_prev) * gld[life[-1]] * HEDGE_BPS / 1e4
        payoff = abs(gld[life[-1]] - K)
        lr = np.log(gld.loc[life]).diff().dropna()
        res.append({
            "date": t, "expiry": exp, "strike": K, "S": S0, "premium": prem,
            "iv_real": iv0, "gvz": gvz.get(t, np.nan),
            "rv_life": lr.std() * math.sqrt(252),
            "unhedged_long": (payoff - prem) / prem,
            "hedged_long": (payoff - prem + hedge - cost) / prem,
        })
    return pd.DataFrame(res).set_index("date")


def main() -> int:
    panel = pd.read_csv(PANEL, index_col=0, parse_dates=True)
    plan = plan_entries(panel["gld"].dropna())
    bars = fetch_bars(symbols_for(plan))
    r = run(panel, plan, bars)
    out = os.path.join(LOGS, "gld_straddles_real.csv")
    r.to_csv(out)
    print(f"\n{len(r)} entry days priced from real trades "
          f"({r.index[0].date()} -> {r.index[-1].date()}), wrote {out}")
    print("\n=== Proxy check: real straddle implied vol vs GVZ ===")
    d = r["iv_real"] - r["gvz"]
    print(f"mean(real - GVZ) {d.mean():+.4f}  median {d.median():+.4f}  "
          f"corr {r['iv_real'].corr(r['gvz']):.3f}  |diff|>3 vol pts {np.mean(d.abs() > 0.03):.1%}")
    print("\n=== Real straddles, held to expiry ===")
    print(f"realized / implied (median)  {np.median(r['rv_life'] / r['iv_real']):.3f}")
    for col in ("unhedged_long", "hedged_long"):
        net_long = r[col] - 2 * OPT_SPREAD
        net_short = -r[col] - 2 * OPT_SPREAD
        print(f"{col:14s} gross mean {r[col].mean():+.3f} | net long {net_long.mean():+.3f} "
              f"(win {np.mean(net_long > 0):.2f}) | net short {net_short.mean():+.3f} "
              f"(win {np.mean(net_short > 0):.2f}, worst {net_short.min():+.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
