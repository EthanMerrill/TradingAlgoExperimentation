#!/usr/bin/env python3
"""
GARP rank rotation: hold the 20 stocks with the best growth and cheapest P/E
relative to their own industry, rebalanced monthly.

Idea
----
Growth at a reasonable price. A stock is in the BASKET on a decision day when,
against its industry peers in the universe:

* its trailing growth is ABOVE the industry median, and
* its trailing P/E (positive earnings only) is BELOW the industry median.

Basket stocks are ranked by a composite: percentile rank of growth within the
industry + percentile rank of earnings yield (E/P) within the industry. The
portfolio holds the top ``--top-n`` (default 20), equal weight.

Two growth measures are run side by side (``--growth``):

* ``revenue`` -- TTM revenue vs the TTM revenue a year earlier.
* ``eps``     -- TTM diluted EPS vs a year earlier (prior TTM EPS must be > 0).

Rules
-----
* Monthly rebalance: decision at the close of the last session of the month,
  trades at the next open. Names leaving the top N are sold; new names bought;
  every holding is reset to 1/N of equity.
* Hard exits (weekly by default, ``--exit-check``): a holding is sold at the
  next open when it leaves the basket because growth fell below the industry
  median, P/E rose above it, or TTM EPS turned non-positive. The cash waits
  for the next monthly rebalance.
* Delisted / data ends: exit at the last close ("data_end").
* Costs: ``--cost-bps`` per side on traded notional. Fractional shares, fully
  invested, no cash floor.

Data (no lookahead)
-------------------
* Prices: Alpaca daily bars. Returns use total-return (split+dividend)
  adjusted bars; P/E uses RAW closes.
* Fundamentals: SEC EDGAR XBRL companyfacts. Each quarter's value is the
  FIRST one filed (no restatements) and is usable only from the session after
  its ``filed`` date. Q4 = annual - (Q1+Q2+Q3).
* EPS units: EPS is in shares as of its filing date; Alpaca split history
  converts it to shares as of the decision day before dividing into price.
* Industry: SEC SIC code, 2-digit major group (fallback to the 1-digit
  division when fewer than ``--min-peers`` valid peers). Financials
  (SIC 6000-6799) excluded by default.
* Universe: point-in-time, active + delisted listings, price band + top N by
  trailing dollar volume (same as momentum_rank_backtest ``--universe pit``).

Benchmarks: SPY (total return), equal-weight universe, equal-weight whole
basket, and ``--random-runs`` portfolios that pick N random basket names each
month under the same rules (the real ranking's percentile among them).

Read-only: fetches data, places no orders. Writes a run folder under
research/logs/garp_<stamp>/ (run.log, trades, rebalances, coverage, equity,
summary, report.md, comparison.md).

Results and conclusion: app/research/garp_rank_results.md. To repeat them:

    python app/research/garp_rank_backtest.py --end 2026-12-04 \\
        --value pe peg pe_3y pe_rel --growth revenue eps

Downloads go to research/cache/garp and are reused, so a second run with the
same ``--end`` needs no network. The first one needs Alpaca keys (.env) and
``--sec-user-agent "Name email@x.com"`` (or SEC_USER_AGENT).
"""
import argparse
import gzip
import json
import logging
import os
import pickle
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # noqa: E402
sys.path.insert(0, HERE)  # noqa: E402

from momentum_rank_backtest import (  # noqa: E402
    fetch_daily_panel, is_common_stock, pit_universe)

logger = logging.getLogger("garp_rank")

CACHE_DIR = os.path.join(HERE, "cache", "garp")
LOG_ROOT = os.path.join(HERE, "logs")

EPS_TAGS = ["EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted",
            "EarningsPerShareBasic"]
REV_TAGS = ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
            "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
            "SalesRevenueGoodsNet"]
FORMS = {"10-Q", "10-K", "10-Q/A", "10-K/A", "10-KT", "10-QT"}
SIC_GROUPS = {'1': 'Agricultural Production-Crops', '2': 'Agricultural Production-Livestock', '7': 'Agricultural Services', '8': 'Forestry', '9': 'Fishing', '10': 'Metal Mining', '12': 'Coal Mining', '13': 'Oil & Gas Extraction', '14': 'Nonmetallic Minerals', '15': 'Building Construction', '16': 'Heavy Construction', '17': 'Construction Special Trade', '20': 'Food Products', '21': 'Tobacco', '22': 'Textile Mills', '23': 'Apparel', '24': 'Lumber & Wood', '25': 'Furniture', '26': 'Paper', '27': 'Printing & Publishing', '28': 'Chemicals & Pharma', '29': 'Petroleum Refining', '30': 'Rubber & Plastics', '31': 'Leather', '32': 'Stone, Clay & Glass', '33': 'Primary Metals', '34': 'Fabricated Metals', '35': 'Industrial Machinery & Computers', '36': 'Electronics & Semiconductors', '37': 'Transportation Equipment', '38': 'Instruments & Medical Devices', '39': 'Misc Manufacturing', '40': 'Railroads', '41': 'Transit', '42': 'Trucking & Warehousing', '44': 'Water Transportation', '45': 'Air Transportation', '46': 'Pipelines', '47': 'Transportation Services', '48': 'Communications', '49': 'Electric, Gas & Sanitary', '50': 'Wholesale-Durable', '51': 'Wholesale-Nondurable', '52': 'Building Materials Retail', '53': 'General Merchandise Stores', '54': 'Food Stores', '55': 'Auto Dealers & Gas Stations', '56': 'Apparel Stores', '57': 'Home Furniture Stores', '58': 'Eating & Drinking Places', '59': 'Misc Retail', '60': 'Banks', '61': 'Credit Institutions', '62': 'Brokers & Dealers', '63': 'Insurance Carriers', '64': 'Insurance Agents', '65': 'Real Estate', '67': 'Holding & Investment Offices', '70': 'Hotels', '72': 'Personal Services', '73': 'Business Services & Software', '75': 'Auto Repair & Services', '76': 'Misc Repair', '78': 'Motion Pictures', '79': 'Amusement & Recreation', '80': 'Health Services', '81': 'Legal Services', '82': 'Educational Services', '83': 'Social Services', '87': 'Engineering & Management Services', '89': 'Misc Services', '99': 'Nonclassifiable'}
SIC_DIVISIONS = {'D0': 'Division: Agriculture', 'D1': 'Division: Mining & Construction', 'D2': 'Division: Manufacturing (non-durable)', 'D3': 'Division: Manufacturing (durable)', 'D4': 'Division: Transportation & Utilities', 'D5': 'Division: Wholesale & Retail', 'D6': 'Division: Finance', 'D7': 'Division: Services', 'D8': 'Division: Services (health/professional)', 'D9': 'Division: Public Admin / Other'}
STALE_DAYS = 200          # last fiscal quarter older than this -> fundamentals stale
ANNUALIZE = 252


# ---------------------------------------------------------------------------
# Logging / run folder
# ---------------------------------------------------------------------------

def setup_logging(run_dir: str) -> None:
    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)
    con = logging.StreamHandler(sys.stdout)
    con.setLevel(logging.INFO)
    con.setFormatter(fmt)
    fh = logging.FileHandler(os.path.join(run_dir, "run.log"))
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    root.addHandler(con)
    root.addHandler(fh)
    for noisy in ("urllib3", "alpaca", "requests"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# SEC EDGAR
# ---------------------------------------------------------------------------

class MissingUserAgent(RuntimeError):
    """A download from SEC is needed but no contact User-Agent was given."""


class SEC:
    """Throttled, cached EDGAR client (SEC fair access: <= 10 req/s, UA with contact)."""

    def __init__(self, user_agent: Optional[str], min_interval: float = 0.13,
                 fresh_after: Optional[datetime] = None):
        """``user_agent`` is only needed once something has to be downloaded.
        Cache files written before ``fresh_after`` (the backtest end date) are
        downloaded again: they would miss filings made since."""
        self.user_agent = user_agent
        self.fresh_after = fresh_after
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": user_agent or "", "Accept-Encoding": "gzip, deflate"})
        self.min_interval = min_interval
        self._last = 0.0
        self.calls = 0
        self.cache_hits = 0

    def is_cached(self, path: str) -> bool:
        if not os.path.exists(path):
            return False
        return (self.fresh_after is None
                or datetime.fromtimestamp(os.path.getmtime(path)).date() >= self.fresh_after.date())

    def get_json(self, url: str, cache_path: Optional[str] = None):
        if cache_path and self.is_cached(cache_path):
            self.cache_hits += 1
            with gzip.open(cache_path, "rb") as f:
                return pickle.load(f)
        if not self.user_agent:
            raise MissingUserAgent(f"{url} is not cached; pass --sec-user-agent (or set SEC_USER_AGENT)")
        data = None
        for attempt in range(5):
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            self.calls += 1
            try:
                r = self.s.get(url, timeout=60)
            except requests.RequestException as e:
                logger.warning("SEC %s attempt %d: %s", url, attempt + 1, e)
                time.sleep(2 * (attempt + 1))
                continue
            if r.status_code == 404:
                data = {}
                break
            if r.status_code in (429, 500, 502, 503, 504):
                logger.warning("SEC %s -> %d, backing off", url, r.status_code)
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            data = r.json()
            break
        if data is None:
            raise RuntimeError(f"SEC fetch failed: {url}")
        return data

    @staticmethod
    def save(obj, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with gzip.open(path, "wb") as f:
            pickle.dump(obj, f)


_SUFFIX_RE = re.compile(
    r"\b(common stock|ordinary shares?|class [a-c]|shares|new|the|inc|incorporated|corp|"
    r"corporation|co|company|ltd|limited|plc|lp|llc|sa|nv|ag|holdings?|group|de|del)\b")


def norm_name(name: str) -> str:
    n = re.sub(r"[^a-z0-9 ]", " ", (name or "").lower())
    n = _SUFFIX_RE.sub(" ", n)
    return re.sub(r"\s+", " ", n).strip()


def map_ciks(sec: SEC, symbols: List[str], assets: pd.DataFrame,
             first_year: int, last_year: int) -> Tuple[Dict[str, List[int]], pd.DataFrame]:
    """symbol -> [CIK, ...]. Current SEC ticker map first; delisted names by
    exact normalized-name match against EDGAR filer names (from XBRL frames).
    A ticker-mapped company also gets every other CIK with the same normalized
    name: a reorganization into a new holding company (e.g. XOM 2025) files
    under a new CIK and the history stays under the old one."""
    tick_path = os.path.join(CACHE_DIR, "company_tickers.pkl.gz")
    tick_cached = sec.is_cached(tick_path)
    tick = sec.get_json("https://www.sec.gov/files/company_tickers.json", tick_path)
    if not tick_cached:
        SEC.save(tick, tick_path)
    by_ticker = {v["ticker"].upper().replace("-", "."): int(v["cik_str"]) for v in tick.values()}

    names: Dict[int, str] = {}
    for y in range(first_year, last_year + 1):
        for q in range(1, 5):
            if sec.fresh_after and pd.Period(f"{y}Q{q}").end_time > sec.fresh_after:
                continue    # quarter not over yet at the backtest end date
            path = os.path.join(CACHE_DIR, "frames", f"eps_CY{y}Q{q}.pkl.gz")
            fr = sec.get_json("https://data.sec.gov/api/xbrl/frames/us-gaap/"
                              f"EarningsPerShareDiluted/USD-per-shares/CY{y}Q{q}.json", path)
            if fr and not sec.is_cached(path):
                SEC.save({"data": [{"cik": d["cik"], "entityName": d["entityName"]}
                                   for d in fr.get("data", [])]}, path)
            for d in fr.get("data", []):
                names[int(d["cik"])] = d["entityName"]
    by_name: Dict[str, set] = {}
    for cik, nm in names.items():
        by_name.setdefault(norm_name(nm), set()).add(cik)
    logger.info("SEC: %d tickers in current map, %d filer names from XBRL frames",
                len(by_ticker), len(names))

    status = assets.set_index("symbol")["status"].to_dict()
    aname = assets.set_index("symbol")["name"].to_dict()
    out, rows = {}, []
    for s in symbols:
        how = "unmapped"
        nm = aname.get(s, "")
        cands = by_name.get(norm_name(nm), set()) if norm_name(nm) else set()
        if s in by_ticker and status.get(s) == "active":
            prim = by_ticker[s]
            sec_nm = norm_name(names.get(prim, ""))
            same = by_name.get(sec_nm, set()) if sec_nm else set()
            out[s], how = [prim] + sorted(same - {prim}), "ticker"
        elif len(cands) == 1:
            out[s], how = [next(iter(cands))], "name_match"
        elif s in by_ticker:
            out[s], how = [by_ticker[s]], "ticker_inactive"
        elif len(cands) > 1:
            how = "ambiguous_name"
        rows.append({"symbol": s, "status": status.get(s, "?"), "name": aname.get(s, ""),
                     "cik": out.get(s, [None])[0], "extra_ciks": " ".join(map(str, out.get(s, [])[1:])),
                     "mapped_by": how})
    return out, pd.DataFrame(rows)


def load_company(sec: SEC, cik: int) -> dict:
    """Compact per-CIK record: SIC + the EPS/revenue facts we use."""
    path = os.path.join(CACHE_DIR, "companies", f"{cik}.pkl.gz")
    if sec.is_cached(path):
        sec.cache_hits += 1
        with gzip.open(path, "rb") as f:
            return pickle.load(f)
    sub = sec.get_json(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
    facts = sec.get_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")
    gaap = (facts or {}).get("facts", {}).get("us-gaap", {})
    rows = []
    for metric, tags in (("eps", EPS_TAGS), ("rev", REV_TAGS)):
        for pri, tag in enumerate(tags):
            for unit, items in gaap.get(tag, {}).get("units", {}).items():
                if metric == "rev" and unit != "USD":
                    continue
                for it in items:
                    if it.get("form") in FORMS and it.get("start") and it.get("filed"):
                        rows.append((metric, pri, it["start"], it["end"], float(it["val"]),
                                     it["filed"]))
    rec = {"cik": cik, "name": (sub or {}).get("name", ""),
           "sic": int(sub["sic"]) if (sub or {}).get("sic") else None,
           "sic_desc": (sub or {}).get("sicDescription", ""),
           "facts": rows}
    SEC.save(rec, path)
    return rec


# ---------------------------------------------------------------------------
# Splits (Alpaca corporate actions)
# ---------------------------------------------------------------------------

def load_splits(symbols: List[str], start: str, end: str) -> Dict[str, List[Tuple[pd.Timestamp, float]]]:
    """symbol -> [(ex_date, new/old)] from Alpaca corporate actions (cached)."""
    path = os.path.join(CACHE_DIR, f"splits_{start}_{end}.pkl.gz")
    cached = {}
    if os.path.exists(path):
        with gzip.open(path, "rb") as f:
            cached = pickle.load(f)
    todo = [s for s in symbols if s not in cached]
    if todo:
        from data_provider import data_provider  # pylint: disable=import-outside-toplevel
        data_provider._ensure_clients()  # pylint: disable=protected-access
        from config import globalConfig  # type: ignore  # pylint: disable=import-outside-toplevel
        key, secret = _alpaca_keys(globalConfig)
        h = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
        for i in range(0, len(todo), 100):
            batch = todo[i:i + 100]
            for s in batch:
                cached[s] = []
            token = None
            while True:
                params = {"symbols": ",".join(batch), "types": "forward_split,reverse_split",
                          "start": start, "end": end, "limit": 1000}
                if token:
                    params["page_token"] = token
                r = requests.get("https://data.alpaca.markets/v1/corporate-actions",
                                 headers=h, params=params, timeout=60)
                r.raise_for_status()
                j = r.json()
                ca = j.get("corporate_actions", {})
                for kind in ("forward_splits", "reverse_splits"):
                    for x in ca.get(kind, []):
                        if x.get("symbol") in cached and x.get("old_rate"):
                            cached[x["symbol"]].append(
                                (pd.Timestamp(x["ex_date"]), float(x["new_rate"]) / float(x["old_rate"])))
                token = j.get("next_page_token")
                if not token:
                    break
            logger.info("Splits: %d/%d symbols", min(i + 100, len(todo)), len(todo))
        SEC.save(cached, path)
    n = sum(1 for s in symbols if cached.get(s))
    logger.info("Splits: %d of %d symbols had a split/reverse split", n, len(symbols))
    return {s: sorted(cached.get(s, [])) for s in symbols}


def _alpaca_keys(cfg) -> Tuple[str, str]:
    for k_attr, s_attr in (("ALPACA_API_KEY", "ALPACA_SECRET_KEY"), ("API_KEY", "SECRET_KEY")):
        if getattr(cfg, k_attr, None) and getattr(cfg, s_attr, None):
            return getattr(cfg, k_attr), getattr(cfg, s_attr)
    env = os.environ.get("ENVIRONMENT", "dev").upper()
    if env == "PROD":
        return os.environ["ALPACA_LIVE_KEY"], os.environ["ALPACA_LIVE_SECRET"]
    return os.environ[f"ALPACA_{env}_PAPER_KEY"], os.environ[f"ALPACA_{env}_PAPER_SECRET"]


def split_factor(splits: List[Tuple[pd.Timestamp, float]], dates: np.ndarray) -> np.ndarray:
    """Cumulative split multiplier C(t) = prod(new/old for ex_date <= t)."""
    out = np.ones(len(dates))
    for ex, ratio in splits:
        out[dates >= np.datetime64(ex)] *= ratio
    return out


# ---------------------------------------------------------------------------
# Fundamentals -> point-in-time TTM metrics
# ---------------------------------------------------------------------------

def quarterly_table(rec: dict, splits) -> pd.DataFrame:
    """First-filed quarterly EPS (in shares at its filing date) and revenue,
    with Q4 derived from the annual figure."""
    if not rec.get("facts"):
        return pd.DataFrame()
    f = pd.DataFrame(rec["facts"], columns=["metric", "pri", "start", "end", "val", "filed"])
    for c in ("start", "end", "filed"):
        f[c] = pd.to_datetime(f[c])
    f["dur"] = (f["end"] - f["start"]).dt.days
    out = {}
    for metric in ("eps", "rev"):
        m = f[f["metric"] == metric]
        if m.empty:
            continue
        # one value per (end, duration class): the FIRST filed, whatever the tag
        # (tag priority only breaks ties on the same filing). Preferring a tag
        # outright would skip a value filed under an older tag (e.g. 2017
        # SalesRevenueNet) and wait for a later comparative under the new tag.
        m = m.assign(kind=np.where(m["dur"].between(80, 100), "Q",
                                   np.where(m["dur"].between(350, 380), "FY", "")))
        m = m[m["kind"] != ""]
        m = m.sort_values(["filed", "pri"]).drop_duplicates(["kind", "end"])
        q = m[m["kind"] == "Q"][["start", "end", "val", "filed"]]
        fy = m[m["kind"] == "FY"]
        add = []
        for _, a in fy.iterrows():
            if ((q["end"] - a["end"]).abs() <= pd.Timedelta(days=7)).any():
                continue
            inside = q[(q["start"] >= a["start"] - pd.Timedelta(days=10))
                       & (q["end"] <= a["end"] - pd.Timedelta(days=60))]
            if len(inside) != 3:
                continue
            if metric == "eps":   # bring Q1-Q3 to share units at the annual filing date
                vals = [r.val / _mult(splits, r.filed, a["filed"]) for r in inside.itertuples()]
            else:
                vals = list(inside["val"])
            add.append({"start": inside["end"].max() + pd.Timedelta(days=1), "end": a["end"],
                        "val": a["val"] - sum(vals), "filed": a["filed"]})
        if add:
            q = pd.concat([q, pd.DataFrame(add)], ignore_index=True)
        out[metric] = q.sort_values("end").drop_duplicates("end")
    if not out:
        return pd.DataFrame()
    t = None
    for metric, q in out.items():
        q = q.rename(columns={"val": metric, "filed": f"{metric}_filed"})[["end", metric, f"{metric}_filed"]]
        t = q if t is None else pd.merge_asof(
            t.sort_values("end"), q.sort_values("end"), on="end",
            tolerance=pd.Timedelta(days=7), direction="nearest")
    return t.reset_index(drop=True)


def _mult(splits, d1, d2) -> float:
    """Shares multiplier from d1 to d2 (split ratios with ex_date in (d1, d2])."""
    m = 1.0
    for ex, ratio in splits:
        if d1 < ex <= d2:
            m *= ratio
        elif d2 < ex <= d1:
            m /= ratio
    return m


def ttm_events(q: pd.DataFrame, splits) -> pd.DataFrame:
    """At each filing date: TTM EPS (in shares at that date), TTM revenue,
    revenue growth and EPS growth vs the prior TTM, last fiscal quarter end."""
    if q.empty or "eps" not in q:
        return pd.DataFrame()
    q = q.copy()
    q["known"] = q[[c for c in ("eps_filed", "rev_filed") if c in q]].max(axis=1)
    rows = []
    for f in sorted(q["eps_filed"].dropna().unique()):
        f = pd.Timestamp(f)
        k = q[q["eps_filed"] <= f].sort_values("end")
        if len(k) < 4:
            continue
        win = k.tail(12)
        gaps = win["end"].diff().dt.days.iloc[1:]
        # keep only the most recent run of consecutive quarters
        brk = np.flatnonzero(~gaps.between(75, 105).to_numpy())
        if len(brk):
            win = win.iloc[brk[-1] + 1:]
        if len(win) < 4:
            continue
        eps_now = [r.eps / _mult(splits, r.eps_filed, f) for r in win.itertuples()]
        ttm_eps = float(np.sum(eps_now[-4:]))
        rec = {"filed": f, "last_end": win["end"].iloc[-1], "ttm_eps": ttm_eps,
               "eps_growth": np.nan, "rev_growth": np.nan, "ttm_rev": np.nan,
               "eps_3y_avg": float(np.sum(eps_now) / 3.0) if len(win) == 12 else np.nan}
        if len(win) >= 8:
            prev_eps = float(np.sum(eps_now[-8:-4]))
            if prev_eps > 0:
                rec["eps_growth"] = ttm_eps / prev_eps - 1.0
        last8 = win.tail(8)
        if "rev" in last8:
            rv = last8["rev"].to_numpy(dtype=float)
            rf = last8["rev_filed"]
            ok = np.isfinite(rv) & (rf <= f).to_numpy()
            if ok[-4:].all():
                rec["ttm_rev"] = float(rv[-4:].sum())
                if len(rv) == 8 and ok.all() and rv[:4].sum() > 0:
                    rec["rev_growth"] = rv[-4:].sum() / rv[:4].sum() - 1.0
        rows.append(rec)
    return pd.DataFrame(rows)


def symbol_events(rec: dict, splits) -> Tuple[int, pd.DataFrame]:
    """(number of quarters, ttm_events) for one company record."""
    q = quarterly_table(rec, splits)
    return len(q), ttm_events(q, splits)


# ---------------------------------------------------------------------------
# Prices
# ---------------------------------------------------------------------------

def fetch_raw_close(symbols: List[str], start: datetime, end: datetime, chunk: int = 200) -> pd.DataFrame:
    from alpaca.data.enums import Adjustment  # pylint: disable=import-outside-toplevel
    from alpaca.data.requests import StockBarsRequest  # pylint: disable=import-outside-toplevel
    from alpaca.data.timeframe import TimeFrame  # pylint: disable=import-outside-toplevel
    from data_provider import data_provider  # pylint: disable=import-outside-toplevel
    parts = []
    for i in range(0, len(symbols), chunk):
        batch = symbols[i:i + chunk]
        for attempt in range(4):
            try:
                df = data_provider.historical_client.get_stock_bars(StockBarsRequest(
                    symbol_or_symbols=batch, timeframe=TimeFrame.Day, start=start, end=end,
                    adjustment=Adjustment.RAW)).df
                break
            except Exception as e:  # pylint: disable=broad-exception-caught
                bad = re.search(r"invalid symbol: ([^\"']+)", str(e))
                if bad and bad.group(1) in batch:
                    batch = [b for b in batch if b != bad.group(1)]
                    continue
                logger.warning("Raw batch %d attempt %d: %s", i // chunk, attempt + 1, e)
                time.sleep(5 * (attempt + 1))
                df = None
        if df is not None and not df.empty:
            df = df.reset_index()
            df["date"] = (pd.to_datetime(df["timestamp"], utc=True)
                          .dt.tz_convert("US/Eastern").dt.tz_localize(None).dt.normalize())
            parts.append(df.pivot_table(index="date", columns="symbol", values="close"))
        logger.info("Raw closes: %d/%d symbols", min(i + chunk, len(symbols)), len(symbols))
    out = pd.concat(parts, axis=1).sort_index()
    return out.loc[:, ~out.columns.duplicated()]


def cached(path: str, fn):
    if os.path.exists(path):
        logger.info("Loading cache %s", os.path.relpath(path, HERE))
        return pd.read_pickle(path)
    obj = fn()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.to_pickle(obj, path)
    return obj


def load_assets() -> pd.DataFrame:
    """Active + inactive US-equity assets (symbol with _DELISTED stripped)."""
    from data_provider import data_provider, is_leveraged_or_inverse_fund  # pylint: disable=import-outside-toplevel
    major = {"NASDAQ", "NYSE", "ARCA", "BATS", "AMEX"}
    rows = []
    for status in ("active", "inactive"):
        for r in data_provider.trading_client.get("/assets", {"status": status, "asset_class": "us_equity"}):
            if not isinstance(r, dict) or not r.get("symbol"):
                continue
            ex = r.get("exchange")
            if not (ex in major or (status == "active" and ex == "OTC")):
                continue
            if is_leveraged_or_inverse_fund(r.get("name")):
                continue
            sym = r["symbol"].replace("_DELISTED", "")
            if re.fullmatch(r"[A-Z]+([./][A-Z]+)?", sym):
                rows.append({"symbol": sym, "name": r.get("name") or "", "status": status})
    df = pd.DataFrame(rows)
    # an active listing wins over an old delisted one with the same ticker
    df["o"] = (df["status"] != "active").astype(int)
    reused = df[df.duplicated("symbol", keep=False)]["symbol"].nunique()
    logger.info("Assets: %d listings; %d tickers appear both active and delisted (reused)",
                len(df), reused)
    return df.sort_values(["symbol", "o"]).drop_duplicates("symbol").drop(columns="o")


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------

def pct_rank_in_group(values: pd.Series, groups: pd.Series) -> pd.Series:
    return values.groupby(groups).rank(pct=True)


def build_signal_frames(dates: List[pd.Timestamp], member: pd.DataFrame, raw_close: pd.DataFrame,
                        fund: Dict[str, pd.DataFrame], splits, sic: Dict[str, int],
                        growth_col: str, min_peers: int, excl_fin: bool, value: str = "pe",
                        peg_cap: float = 0.5) -> Dict[pd.Timestamp, pd.DataFrame]:
    """Per decision date: every universe member with metrics, validity reason,
    industry medians, basket flag, composite score and rank.

    ``value`` is the valuation measure (lower = cheaper):
      pe     -- price / TTM EPS
      pe_3y  -- price / average annual EPS over the last 12 quarters
      pe_rel -- P/E / the stock's own median P/E over the prior 3 years
                (decision dates only, >= 26 observations)
      peg    -- P/E / (growth % capped at peg_cap); growth must be > 0
    pe, pe_3y, pe_rel: basket = growth > industry median AND value < industry
    median; score = growth pct + cheapness pct within the industry.
    peg: basket = PEG < industry median PEG; score = 2 x cheapness pct
    (growth is already inside PEG)."""
    syms = list(member.columns)
    darr = np.array(dates, dtype="datetime64[ns]")
    # as-of fundamentals per symbol at each decision date (filed strictly before d)
    cols = {k: np.full((len(dates), len(syms)), np.nan) for k in
            ("ttm_eps", "growth", "pe", "age_days", "eps_3y")}
    for j, s in enumerate(syms):
        ev = fund.get(s)
        if ev is None or ev.empty:
            continue
        fd = ev["filed"].to_numpy(dtype="datetime64[ns]")
        idx = np.searchsorted(fd, darr, side="left") - 1
        ok = idx >= 0
        ii = np.where(ok, idx, 0)
        eps = np.where(ok, ev["ttm_eps"].to_numpy()[ii], np.nan)
        g = np.where(ok, ev[growth_col].to_numpy()[ii], np.nan)
        e3 = np.where(ok, ev["eps_3y_avg"].to_numpy()[ii], np.nan)
        last_end = ev["last_end"].to_numpy(dtype="datetime64[ns]")[ii]
        age = (darr - last_end) / np.timedelta64(1, "D")
        sp = splits.get(s, [])
        if sp:
            c_d = split_factor(sp, darr)
            c_f = split_factor(sp, fd[ii])
            eps = eps / (c_d / c_f)      # EPS into shares at decision date
            e3 = e3 / (c_d / c_f)
        px = raw_close[s].reindex(dates).to_numpy() if s in raw_close else np.full(len(dates), np.nan)
        cols["ttm_eps"][:, j] = eps
        cols["eps_3y"][:, j] = e3
        cols["growth"][:, j] = g
        with np.errstate(divide="ignore", invalid="ignore"):
            cols["pe"][:, j] = np.where(eps > 0, px / eps, np.nan)
        cols["age_days"][:, j] = np.where(ok, age, np.nan)
        cols.setdefault("px", np.full((len(dates), len(syms)), np.nan))[:, j] = px

    with np.errstate(divide="ignore", invalid="ignore"):
        if value == "pe":
            val = cols["pe"].copy()
        elif value == "pe_3y":
            val = np.where(cols["eps_3y"] > 0, cols["px"] / cols["eps_3y"], np.nan)
        elif value == "pe_rel":
            pe_df = pd.DataFrame(cols["pe"], index=pd.DatetimeIndex(dates))
            hist = pe_df.shift(1).rolling("1095D", min_periods=26).median()
            val = (pe_df / hist).to_numpy()
        elif value == "peg":
            gc = np.minimum(cols["growth"], peg_cap)
            val = np.where(gc > 0, cols["pe"] / (gc * 100.0), np.nan)
        else:
            raise ValueError(value)
    cols["value"] = val

    sic_s = pd.Series({s: sic.get(s) for s in syms}, dtype="float")
    out = {}
    for i, d in enumerate(dates):
        m = member.loc[d].to_numpy(dtype=bool)
        df = pd.DataFrame({k: v[i, m] for k, v in cols.items()}, index=np.array(syms)[m])
        df["sic"] = sic_s.reindex(df.index)
        reason = pd.Series("ok", index=df.index)
        reason[df["sic"].isna()] = "no_sec_mapping"
        if excl_fin:
            reason[(reason == "ok") & df["sic"].between(6000, 6799)] = "financial_excluded"
        reason[(reason == "ok") & df["age_days"].isna()] = "no_fundamentals"
        reason[(reason == "ok") & (df["age_days"] > STALE_DAYS)] = "stale_fundamentals"
        reason[(reason == "ok") & ~(df["ttm_eps"] > 0)] = "eps_nonpositive"
        reason[(reason == "ok") & df["pe"].isna()] = "no_price"
        reason[(reason == "ok") & df["growth"].isna()] = "growth_undefined"
        if value == "peg":
            reason[(reason == "ok") & ~(df["growth"] > 0)] = "growth_nonpositive"
        reason[(reason == "ok") & df["value"].isna()] = f"no_{value}"
        ok = reason == "ok"
        df["ind"] = (df["sic"] // 100).astype("Int64").astype(str)
        cnt = df[ok].groupby("ind").size()
        small = ok & (df["ind"].map(cnt).fillna(0) < min_peers)
        df.loc[small, "ind"] = "D" + (df.loc[small, "sic"] // 1000).astype("Int64").astype(str)
        cnt = df[ok].groupby("ind").size()
        reason[ok & (df["ind"].map(cnt).fillna(0) < min_peers)] = "industry_too_small"
        ok = reason == "ok"
        v = df[ok]
        med_v = v.groupby("ind")["value"].median()
        med_g = v.groupby("ind")["growth"].median()
        df["n_peers"] = df["ind"].map(cnt)
        df["ind_med_value"] = df["ind"].map(med_v)
        df["ind_med_growth"] = df["ind"].map(med_g)
        df["valid"] = ok
        # growth condition (PEG already contains growth, so it has none)
        df["growth_ok"] = True if value == "peg" else df["growth"] > df["ind_med_growth"]
        above_g = df["growth_ok"].astype(bool)
        below_v = df["value"] < df["ind_med_value"]
        df["in_basket"] = ok & above_g & below_v
        # why a valid name is NOT in the basket
        reason[ok & ~above_g & ~below_v] = "growth_below_median+value_above_median"
        reason[ok & ~above_g & below_v] = "growth_below_median"
        reason[ok & above_g & ~below_v] = "value_above_median"
        reason[df["in_basket"]] = "in_basket"
        df["status"] = reason
        df["score"] = np.nan
        cheap = pct_rank_in_group(1.0 / v["value"], v["ind"])
        df.loc[ok, "score"] = (2.0 * cheap if value == "peg"
                               else pct_rank_in_group(v["growth"], v["ind"]) + cheap)
        df["rank"] = df["score"].where(df["in_basket"]).rank(ascending=False, method="first")
        df["basket_size"] = int(df["in_basket"].sum())
        out[d] = df
    return out


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

HARD_EXIT = {"growth_below_median", "value_above_median", "growth_below_median+value_above_median",
             "eps_nonpositive", "growth_nonpositive"}


class Sim:
    def __init__(self, open_: pd.DataFrame, close: pd.DataFrame, spy_open: pd.Series,
                 spy_close: pd.Series, cost_bps: float, pe_hold_mult: float = 1.0,
                 weekly_pe_exit: bool = True):
        self.dates = close.index
        self.cols = {s: i for i, s in enumerate(close.columns)}
        self.o = open_.to_numpy(dtype=float)
        self.c = close.to_numpy(dtype=float)
        self.c_ff = close.ffill().to_numpy(dtype=float)
        self.spy_o, self.spy_c = spy_open, spy_close
        self.cost = cost_bps / 1e4
        # P/E rule for names ALREADY held: keep while P/E < pe_hold_mult x the
        # industry median (1.0 = same rule as entry; inf = no P/E exit at all).
        self.pe_hold_mult = pe_hold_mult
        self.weekly_pe_exit = weekly_pe_exit
        valid = np.isfinite(self.c)
        last = np.where(valid.any(axis=0), len(self.dates) - 1 - np.argmax(valid[::-1], axis=0), -1)
        self.last_valid = dict(zip(close.columns, last))

    def holds(self, sig: pd.DataFrame, s: str) -> bool:
        """Held name still qualifies: valid, growth above the industry median,
        P/E below pe_hold_mult x the industry median."""
        if s not in sig.index:
            return False
        r = sig.loc[s]
        return bool(r["valid"] and r["growth_ok"]
                    and r["value"] < self.pe_hold_mult * r["ind_med_value"])

    def run(self, signals: Dict[pd.Timestamp, pd.DataFrame], rebal: List[pd.Timestamp],
            checks: List[pd.Timestamp], cash0: float, top_n: Optional[int], pick: str = "rank",
            rng=None, detail: bool = True, names=None, ind_label=None):
        D = self.dates
        nxt = {d: D[D.get_loc(d) + 1] for d in set(rebal) | set(checks) if D.get_loc(d) + 1 < len(D)}
        events = {}
        for d in checks:
            if d in nxt:
                events[nxt[d]] = ("check", d)
        for d in rebal:
            if d in nxt:
                events[nxt[d]] = ("rebalance", d)
        start = D[0]
        cash = cash0
        pos: Dict[str, dict] = {}
        trades, rebal_log = [], []
        eq, eq_idx = [], []
        turnover = 0.0

        def snap(sig, s):
            if sig is None or s not in sig.index:
                return {"rank": np.nan, "score": np.nan, "pe": np.nan, "value": np.nan,
                        "growth": np.nan, "ind": "", "ind_med_value": np.nan, "ind_med_growth": np.nan,
                        "n_peers": np.nan, "status": "left_universe"}
            r = sig.loc[s]
            return {k: r[k] for k in ("rank", "score", "pe", "value", "growth", "ind", "ind_med_value",
                                      "ind_med_growth", "n_peers", "status")}

        def close_pos(s, i, px, px_type, reason, dec_date, sig):
            nonlocal cash, turnover
            p = pos.pop(s)
            proceeds = p["shares"] * px
            fee = self.cost * proceeds
            cash += proceeds - fee
            turnover += proceeds
            p["fees"] += fee
            if not detail:
                trades.append({"pnl": proceeds - fee - p["cost_basis"] + 0.0})
                return
            ex = snap(sig, s)
            spy_in = self.spy_o.get(p["entry_date"], np.nan)
            spy_out = (self.spy_o if px_type == "open" else self.spy_c).get(D[i], np.nan)
            pr = px / p["entry_price"] - 1.0
            spy_r = spy_out / spy_in - 1.0
            trades.append({
                "symbol": s, "name": (names or {}).get(s, ""), "industry": p["ind"],
                "industry_label": (ind_label or {}).get(p["ind"], ""),
                "entry_decision": p["entry_decision"].date(), "entry_date": p["entry_date"].date(),
                "entry_price": p["entry_price"], "entry_rank": p["rank"], "entry_score": p["score"],
                "entry_pe": p["pe"], "entry_value": p["value"], "entry_ind_med_value": p["ind_med_value"],
                "entry_growth": p["growth"], "entry_ind_med_growth": p["ind_med_growth"],
                "entry_n_peers": p["n_peers"], "entry_basket_size": p["basket_size"],
                "exit_decision": dec_date.date() if dec_date is not None else None,
                "exit_date": D[i].date(), "exit_price": px, "exit_price_type": px_type,
                "exit_reason": reason, "exit_status": ex["status"], "exit_rank": ex["rank"],
                "exit_pe": ex["pe"], "exit_value": ex["value"], "exit_ind_med_value": ex["ind_med_value"],
                "exit_growth": ex["growth"], "exit_ind_med_growth": ex["ind_med_growth"],
                "hold_days": (D[i] - p["entry_date"]).days,
                "price_return": pr, "spy_return": spy_r, "excess_vs_spy": pr - spy_r,
                "cost_basis": p["cost_basis"], "proceeds": p["proceeds"] + proceeds,
                "fees": p["fees"], "pnl": p["proceeds"] + proceeds - fee - p["cost_basis"],
                "n_resizes": p["n_resizes"]})

        for i in range(D.get_loc(start), len(D)):
            d = D[i]
            # data end: holding has no bars after its last valid close
            for s in [s for s in pos if self.last_valid[s] < i]:
                li = self.last_valid[s]
                close_pos(s, li, self.c[li, self.cols[s]], "close", "data_end", None, None)
            ev = events.get(d)
            if ev:
                kind, dec = ev
                sig = signals.get(dec)
                op = {s: self.o[i, self.cols[s]] for s in pos}
                if kind == "check" and sig is not None:
                    for s in list(pos):
                        st = sig.loc[s, "status"] if s in sig.index else "left_universe"
                        if st in HARD_EXIT and st == "value_above_median" and (
                                not self.weekly_pe_exit or self.holds(sig, s)):
                            continue    # P/E-only breach tolerated by the hold rule
                        if st in HARD_EXIT:
                            px = op[s] if np.isfinite(op[s]) else self.c_ff[i - 1, self.cols[s]]
                            close_pos(s, i, px, "open", f"hard_exit:{st}", dec, sig)
                elif kind == "rebalance" and sig is not None:
                    keep = sig["in_basket"] | sig.index.isin([s for s in pos if self.holds(sig, s)])
                    bk = sig[keep]
                    bk = bk[np.array([s in self.cols and np.isfinite(self.o[i, self.cols[s]])
                                    for s in bk.index], dtype=bool)]   # rows, even when empty
                    if pick == "rank":
                        # stable sort with ticker tie-break: tied scores (common in small
                        # industries) otherwise pick arbitrarily between runs
                        target = list(bk.sort_index().sort_values(
                            "score", ascending=False, kind="stable").index[:top_n])
                    elif pick == "random":
                        target = list(rng.choice(bk.index, size=min(top_n, len(bk)), replace=False))
                    else:
                        target = list(bk.index)
                    n_slots = top_n if top_n else max(len(target), 1)
                    sold = []
                    for s in [s for s in pos if s not in target]:
                        st = sig.loc[s, "status"] if s in sig.index else "left_universe"
                        why = ("rank_drop" if st == "in_basket" or self.holds(sig, s)
                               else f"left_basket:{st}")
                        px = op[s] if np.isfinite(op[s]) else self.c_ff[i - 1, self.cols[s]]
                        sold.append(f"{s}({why})")
                        close_pos(s, i, px, "open", why, dec, sig)
                    equity = cash + sum(p["shares"] * self.o[i, self.cols[s]] for s, p in pos.items())
                    tv = equity / n_slots
                    # resize holdings first (sells free cash), then buys
                    order = sorted(target, key=lambda s: (s not in pos,
                                   -(pos[s]["shares"] * self.o[i, self.cols[s]] - tv) if s in pos else 0))
                    bought = []
                    for s in order:
                        px = self.o[i, self.cols[s]]
                        have = pos[s]["shares"] if s in pos else 0.0
                        want = tv / px
                        delta = want - have
                        if delta > 0:
                            afford = cash / (px * (1 + self.cost))
                            delta = min(delta, afford)
                        if abs(delta) * px < 1e-6:
                            continue
                        notional = abs(delta) * px
                        fee = self.cost * notional
                        turnover += notional
                        if s not in pos:
                            r = sig.loc[s]
                            pos[s] = {"shares": 0.0, "entry_date": d, "entry_decision": dec,
                                      "entry_price": px, "cost_basis": 0.0, "proceeds": 0.0,
                                      "fees": 0.0, "n_resizes": -1, "basket_size": r["basket_size"],
                                      **{k: r[k] for k in ("rank", "score", "pe", "value", "growth", "ind",
                                                           "ind_med_value", "ind_med_growth", "n_peers")}}
                            bought.append(s)
                        p = pos[s]
                        p["n_resizes"] += 1
                        p["fees"] += fee
                        if delta > 0:
                            cash -= notional + fee
                            p["cost_basis"] += notional
                        else:
                            cash += notional - fee
                            p["proceeds"] += notional
                        p["shares"] += delta
                    if detail:
                        rebal_log.append({
                            "decision_date": dec.date(), "exec_date": d.date(),
                            "universe": len(sig), "valid": int(sig["valid"].sum()),
                            "industries": int(sig.loc[sig["valid"], "ind"].nunique()),
                            "basket": int(sig["in_basket"].sum()), "held": len(pos),
                            "bought": " ".join(bought), "sold": " ".join(sold),
                            "n_bought": len(bought), "n_sold": len(sold),
                            "equity": equity, "cash_after": cash,
                            "holdings": " ".join(sorted(pos))})
            mv = sum(p["shares"] * self.c_ff[i, self.cols[s]] for s, p in pos.items())
            eq.append(cash + mv)
            eq_idx.append(d)
        for s in list(pos):
            close_pos(s, len(D) - 1, self.c_ff[-1, self.cols[s]], "close", "window_end", None,
                      None)
        curve = pd.Series(eq, index=pd.DatetimeIndex(eq_idx))
        return curve, pd.DataFrame(trades), pd.DataFrame(rebal_log), turnover


# ---------------------------------------------------------------------------
# Metrics / analysis
# ---------------------------------------------------------------------------

def perf(curve: pd.Series, spy: pd.Series) -> dict:
    r = curve.pct_change().dropna()
    years = max((curve.index[-1] - curve.index[0]).days / 365.25, 1e-9)
    out = {"total_return": curve.iloc[-1] / curve.iloc[0] - 1,
           "cagr": (curve.iloc[-1] / curve.iloc[0]) ** (1 / years) - 1,
           "vol": r.std() * np.sqrt(ANNUALIZE),
           "sharpe": r.mean() / r.std() * np.sqrt(ANNUALIZE) if r.std() > 0 else np.nan,
           "max_drawdown": (curve / curve.cummax() - 1).min()}
    j = pd.concat([r, spy.pct_change()], axis=1, join="inner").dropna()
    if len(j) > 30 and not np.allclose(j.iloc[:, 0], j.iloc[:, 1]):
        y, x = j.iloc[:, 0].to_numpy(), j.iloc[:, 1].to_numpy()
        X = np.column_stack([np.ones(len(x)), x])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ coef
        s2 = resid @ resid / (len(y) - 2)
        se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
        act = y - x
        out.update({"alpha_spy": coef[0] * ANNUALIZE, "alpha_t": coef[0] / se[0],
                    "beta_spy": coef[1], "corr_spy": np.corrcoef(x, y)[0, 1],
                    "tracking_err": act.std() * np.sqrt(ANNUALIZE),
                    "info_ratio": act.mean() / act.std() * np.sqrt(ANNUALIZE) if act.std() > 0 else np.nan})
    return out


def yearly(curves: Dict[str, pd.Series]) -> pd.DataFrame:
    rows = {}
    for k, c in curves.items():
        c = c.dropna()
        y = c.groupby(c.index.year).last()
        prev = y.shift(1)
        prev.iloc[0] = c.iloc[0]
        rows[k] = y / prev - 1
    return pd.DataFrame(rows)


def forward_return_buckets(signals, rebal, open_all: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """Does the selection predict next-month returns? For every valid stock at
    each monthly decision: open-to-open return to the next rebalance, minus
    the equal-weight mean of all valid stocks that month."""
    D = open_all.index
    rows = []
    for a, b in zip(rebal[:-1], rebal[1:]):
        ia, ib = D.get_loc(a) + 1, D.get_loc(b) + 1
        if ib >= len(D):
            break
        sig = signals[a]
        v = sig[sig["valid"]]
        syms = [s for s in v.index if s in open_all.columns]
        r = open_all.iloc[ib][syms] / open_all.iloc[ia][syms] - 1.0
        r = r[np.isfinite(r)]
        if len(r) < 20:
            continue
        ex = r - r.mean()
        v = v.loc[r.index]
        grp = np.where(v["rank"] <= top_n, f"basket top {top_n}",
                       np.where(v["in_basket"], f"basket rank {top_n + 1}+",
                                np.where(v["status"] == "growth_below_median", "not in basket: low growth",
                                         np.where(v["status"] == "value_above_median", "not in basket: expensive",
                                                  "not in basket: both"))))
        for g in np.unique(grp):
            m = grp == g
            rows.append({"month": a.date(), "group": g, "n": int(m.sum()),
                         "mean_excess": float(ex[m].mean())})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    g = df.groupby("group")["mean_excess"]
    return pd.DataFrame({"months": g.size(), "avg_names": df.groupby("group")["n"].mean(),
                         "avg_monthly_excess": g.mean(),
                         "t_stat": g.mean() / (g.std() / np.sqrt(g.size())),
                         "hit_months": g.apply(lambda x: (x > 0).mean())})


def trade_analysis(t: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    if t.empty:
        return {}
    out = {}

    def agg(g):
        return pd.DataFrame({
            "trades": g.size(), "hit_rate": g["price_return"].apply(lambda x: (x > 0).mean()),
            "beat_spy": g["excess_vs_spy"].apply(lambda x: (x > 0).mean()),
            "mean_ret": g["price_return"].mean(), "median_ret": g["price_return"].median(),
            "mean_excess": g["excess_vs_spy"].mean(), "mean_hold_d": g["hold_days"].mean(),
            "total_pnl": g["pnl"].sum()})
    t = t.assign(all="all", entry_year=pd.to_datetime(t["entry_date"]).dt.year,
                 rank_bucket=pd.cut(t["entry_rank"], [0, 5, 10, 20], labels=["1-5", "6-10", "11-20"]),
                 reason=t["exit_reason"].str.replace(r":.*", "", regex=True),
                 hold_bucket=pd.cut(t["hold_days"], [-1, 35, 70, 180, 365, 10**5],
                                    labels=["<=1m", "1-2m", "2-6m", "6-12m", ">1y"]))
    out["overall"] = agg(t.groupby("all"))
    out["by_exit_reason"] = agg(t.groupby("exit_reason")).sort_values("trades", ascending=False)
    out["by_entry_year"] = agg(t.groupby("entry_year"))
    out["by_entry_rank"] = agg(t.groupby("rank_bucket", observed=True))
    out["by_hold"] = agg(t.groupby("hold_bucket", observed=True))
    ind = agg(t.groupby(["industry", "industry_label"]))
    out["by_industry_top15"] = ind.sort_values("trades", ascending=False).head(15)
    cols = ["symbol", "name", "entry_date", "exit_date", "hold_days", "price_return",
            "excess_vs_spy", "pnl", "exit_reason"]
    out["best10"] = t.nlargest(10, "pnl")[cols]
    out["worst10"] = t.nsmallest(10, "pnl")[cols]
    pnl = t["pnl"].sort_values(ascending=False)
    tot = pnl.sum()
    out["concentration"] = pd.DataFrame({
        "total_pnl": [tot], "top10_pnl_share": [pnl.head(10).sum() / tot if tot else np.nan],
        "pnl_ex_top10": [pnl.iloc[10:].sum()], "distinct_symbols": [t["symbol"].nunique()]})
    return out


def fmt_table(df: pd.DataFrame) -> str:
    def f(v):
        if isinstance(v, (float, np.floating)):
            if not np.isfinite(v):
                return ""
            return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.3f}"
        return str(v)
    d = df.copy()
    for c in d.columns:
        d[c] = d[c].map(f)
    return d.to_markdown() if hasattr(d, "to_markdown") and _has_tabulate() else d.to_string()


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import
        return True
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="GARP rank rotation backtest (top N, monthly)")
    ap.add_argument("--test-start", default="2016-07-01")
    ap.add_argument("--end", default=None, help="YYYY-MM-DD (default: yesterday)")
    ap.add_argument("--growth", nargs="+", default=["revenue", "eps"], choices=["revenue", "eps"])
    ap.add_argument("--value", nargs="+", default=["pe"], choices=["pe", "peg", "pe_3y", "pe_rel"],
                    help="valuation measure(s), see build_signal_frames; several are compared "
                         "in comparison.md")
    ap.add_argument("--peg-growth-cap", type=float, default=0.5,
                    help="growth used in PEG is capped at this (0.5 = 50%%)")
    ap.add_argument("--top-n", type=int, default=20)
    ap.add_argument("--exit-check", choices=["weekly", "daily", "none"], default="weekly")
    ap.add_argument("--pit-top", type=int, default=1000, help="universe: top N by 63d median $vol")
    ap.add_argument("--min-price", type=float, default=5.0)
    ap.add_argument("--max-price", type=float, default=1e9)
    ap.add_argument("--min-peak-dv", type=float, default=1_000_000.0)
    ap.add_argument("--min-peers", type=int, default=5)
    ap.add_argument("--include-financials", action="store_true")
    ap.add_argument("--cost-bps", type=float, default=5.0, help="per side")
    ap.add_argument("--cash", type=float, default=100_000.0)
    ap.add_argument("--random-runs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pe-hold-mult", type=float, default=1.0,
                    help="held names may stay until P/E >= this x industry median "
                         "(1.0 = entry rule; 'inf' = no P/E exit)")
    ap.add_argument("--no-weekly-pe-exit", action="store_true",
                    help="skip the weekly P/E hard exit (monthly rule still applies)")
    ap.add_argument("--label", default="", help="suffix for the run folder")
    ap.add_argument("--max-symbols", type=int, default=None, help="quick test: cap listings")
    ap.add_argument("--sec-user-agent", default=os.environ.get("SEC_USER_AGENT"),
                    help="'Name contact@email' (SEC fair-access policy); or env SEC_USER_AGENT")
    ap.add_argument("--cache-dir", default=CACHE_DIR, help="data cache (default: %(default)s)")
    ap.add_argument("--out-dir", default=LOG_ROOT, help="parent of the run folder (default: %(default)s)")
    a = ap.parse_args(argv)
    end = pd.Timestamp(a.end) if a.end else pd.Timestamp.now().normalize() - pd.Timedelta(days=1)
    a.end = end.strftime("%Y-%m-%d")    # recorded in config.json, so a run can be repeated
    a.value = list(dict.fromkeys(a.value))
    a.growth = list(dict.fromkeys(a.growth))
    return a


@dataclass
class Inputs:
    """Everything the backtest needs, before any choice of value or growth measure."""
    open_all: pd.DataFrame          # total-return adjusted opens, date x symbol (incl. SPY)
    close_all: pd.DataFrame         # total-return adjusted closes
    member: pd.DataFrame            # daily point-in-time universe membership, from test_start
    fund: Dict[str, pd.DataFrame]   # symbol -> ttm_events (what was known at each filing date)
    splits: Dict[str, List[Tuple[pd.Timestamp, float]]]
    sic: Dict[str, int]
    raw_close: pd.DataFrame         # unadjusted closes, for P/E
    names: Dict[str, str]           # symbol -> listing name
    cik_mapping: pd.DataFrame
    fund_coverage: pd.DataFrame


def load_inputs(a: argparse.Namespace) -> Inputs:
    """Load (from the cache) or download prices, universe and fundamentals.
    ``a`` comes from ``parse_args``; ``a.end`` must be set."""
    t0 = time.time()
    end = datetime.strptime(a.end, "%Y-%m-%d")
    test_start = pd.Timestamp(a.test_start)
    fetch_start = test_start - timedelta(days=150)
    tag = f"{fetch_start:%Y%m%d}_{end:%Y%m%d}_{a.max_symbols or 'all'}"
    if a.min_peak_dv != 1_000_000.0:
        tag += f"_dv{a.min_peak_dv:.0f}"

    # ---- 1. listings + prices -------------------------------------------------
    assets = cached(os.path.join(CACHE_DIR, f"assets_{end:%Y%m%d}.pkl"), load_assets)
    assets = assets[[is_common_stock(s, n) for s, n in zip(assets["symbol"], assets["name"])]]
    symbols = sorted(assets["symbol"])
    if a.max_symbols:
        rng0 = np.random.default_rng(1)
        symbols = sorted(rng0.choice(symbols, size=min(a.max_symbols, len(symbols)), replace=False))
    logger.info("Listings (common stocks, active+delisted): %d", len(symbols))
    panel = cached(os.path.join(CACHE_DIR, f"panel_all_{tag}.pkl"),
                   lambda: fetch_daily_panel(sorted(set(symbols) | {"SPY"}), fetch_start, end,
                                             min_peak_dv=a.min_peak_dv))
    panel = {k: v.astype("float64") for k, v in panel.items()}
    close_all, open_all = panel["close"], panel["open"]
    stocks = [c for c in close_all.columns if c != "SPY"]
    member = pit_universe(close_all[stocks], panel["volume"][stocks], a.pit_top,
                          a.min_price, a.max_price)
    member = member.loc[test_start:]
    ever = member.any()
    member = member.loc[:, ever[ever].index]
    uni = list(member.columns)
    logger.info("PIT universe: %d symbols ever a member during the test; %d members/day median",
                len(uni), int(member.sum(axis=1).median()))

    # ---- 2. SEC mapping + fundamentals ----------------------------------------
    sec = SEC(a.sec_user_agent, fresh_after=end)
    cik_map, map_df = map_ciks(sec, uni, assets, test_start.year - 3, end.year)
    logger.info("CIK mapping: %s", map_df["mapped_by"].value_counts().to_dict())
    logger.info("CIK mapping by listing status:\n%s",
                pd.crosstab(map_df["status"], map_df["mapped_by"]).to_string())
    splits = load_splits(uni, f"{test_start.year - 4}-01-01", end.strftime("%Y-%m-%d"))

    companies: Dict[int, dict] = {}
    ciks = sorted({c for cs in cik_map.values() for c in cs})
    for n, cik in enumerate(ciks, 1):
        try:
            companies[cik] = load_company(sec, cik)
        except MissingUserAgent:
            raise
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.warning("CIK %s failed: %s", cik, e)
        if n % 250 == 0 or n == len(ciks):
            logger.info("SEC companies: %d/%d (http calls %d, cache hits %d, %.0fs)",
                        n, len(ciks), sec.calls, sec.cache_hits, time.time() - t0)

    fund: Dict[str, pd.DataFrame] = {}
    sic: Dict[str, int] = {}
    sic_desc: Dict[int, str] = {}
    fund_rows = []
    recs_by_sym: Dict[str, dict] = {}
    n_multi = 0
    for s in uni:
        recs = [companies[c] for c in cik_map.get(s, []) if c in companies]
        if not recs:
            continue
        rec = dict(recs[0])
        if len(recs) > 1:   # merge filings across CIKs of the same company
            n_multi += 1
            rec["facts"] = [r for x in recs for r in x.get("facts", [])]
            rec["sic"] = next((x["sic"] for x in recs if x.get("sic")), None)
        if rec.get("sic"):
            sic[s] = rec["sic"]
            sic_desc[rec["sic"]] = rec.get("sic_desc", "")
        recs_by_sym[s] = rec
    # the slow step (pandas per company), so one process per core
    events = Parallel(n_jobs=-1)(
        delayed(symbol_events)(rec, splits.get(s, [])) for s, rec in recs_by_sym.items())
    for (s, rec), (n_quarters, ev) in zip(recs_by_sym.items(), events):
        if not ev.empty:
            fund[s] = ev.sort_values("filed").reset_index(drop=True)
        fund_rows.append({"symbol": s, "cik": rec["cik"], "sec_name": rec["name"], "sic": rec.get("sic"),
                          "quarters": n_quarters, "ttm_events": len(ev),
                          "first_filed": ev["filed"].min() if len(ev) else None,
                          "last_filed": ev["filed"].max() if len(ev) else None,
                          "has_rev_growth": bool(len(ev) and ev["rev_growth"].notna().any()),
                          "has_eps_growth": bool(len(ev) and ev["eps_growth"].notna().any())})
    fund_df = pd.DataFrame(fund_rows)
    logger.info("Fundamentals: %d symbols merged filings from more than one CIK", n_multi)
    logger.info("Fundamentals: %d/%d universe symbols with TTM data; %d with SIC",
                len(fund), len(uni), len(sic))

    # ---- 3. raw closes for P/E --------------------------------------------------
    need = sorted(fund)
    raw_path = os.path.join(CACHE_DIR, f"raw_close_{tag}_{len(need)}.pkl")

    def fetch_raw():
        return fetch_raw_close(need, fetch_start, end).reindex(columns=need)
    raw_close = cached(raw_path, fetch_raw)
    if not set(need) <= set(raw_close.columns):     # same count, other symbols
        os.remove(raw_path)
        raw_close = cached(raw_path, fetch_raw)

    return Inputs(open_all=open_all, close_all=close_all, member=member, fund=fund, splits=splits,
                  sic=sic, raw_close=raw_close, names=assets.set_index("symbol")["name"].to_dict(),
                  cik_mapping=map_df, fund_coverage=fund_df)


def run_measure(a: argparse.Namespace, inp: Inputs, value: str, run_dir: str,
                stamp: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Backtest every growth measure in ``a.growth`` with one valuation measure.
    Writes its files to ``run_dir``; returns (summary, calendar-year returns)."""
    os.makedirs(run_dir, exist_ok=True)
    test_start = pd.Timestamp(a.test_start)
    open_all, close_all, raw_close = inp.open_all, inp.close_all, inp.raw_close
    fund, splits, sic, names = inp.fund, inp.splits, inp.sic, inp.names
    spy_close, spy_open = close_all["SPY"].dropna(), open_all["SPY"].dropna()
    uni = list(inp.member.columns)
    ind_label = {**SIC_GROUPS, **SIC_DIVISIONS}

    # decision dates
    D = close_all.loc[test_start:].index
    s_d = pd.Series(D, index=D)
    rebal = sorted({D[0]} | set(s_d.groupby([D.year, D.month]).last()))
    if a.exit_check == "weekly":
        checks = list(s_d.groupby(D.to_period("W")).last())
    elif a.exit_check == "daily":
        checks = list(D)
    else:
        checks = []
    checks = [d for d in checks if d not in set(rebal)]
    dec_dates = sorted(set(rebal) | set(checks))
    member = inp.member.reindex(dec_dates).fillna(False).astype(bool)
    logger.info("Decision dates: %d monthly rebalances, %d exit checks (%s)",
                len(rebal), len(checks), a.exit_check)

    sim = Sim(open_all.loc[test_start:, uni], close_all.loc[test_start:, uni],
              spy_open.loc[test_start:], spy_close.loc[test_start:], a.cost_bps,
              pe_hold_mult=a.pe_hold_mult, weekly_pe_exit=not a.no_weekly_pe_exit)
    logger.info("P/E hold rule: held names stay while P/E < %.2fx industry median; weekly P/E exit %s",
                a.pe_hold_mult, "OFF" if a.no_weekly_pe_exit else "ON")
    spy_curve = a.cash * spy_close.loc[test_start:] / spy_close.loc[test_start:].iloc[0]
    rets = close_all.loc[test_start:, uni].pct_change(fill_method=None)
    ew = rets.where(inp.member.shift(1, fill_value=False).astype(bool)).mean(axis=1).fillna(0)
    curves = {"SPY": spy_curve, "EW universe": a.cash * (1 + ew).cumprod()}
    summary, coverage_all = [], []

    for g in a.growth:
        gcol = "rev_growth" if g == "revenue" else "eps_growth"
        vname = f"{g}_growth"
        logger.info("=== Variant %s: building signals ===", vname)
        signals = build_signal_frames(dec_dates, member, raw_close, fund, splits, sic, gcol,
                                      a.min_peers, not a.include_financials, value,
                                      a.peg_growth_cap)
        cov = pd.DataFrame([{"decision_date": d.date(), "variant": vname,
                             **sig["status"].value_counts().to_dict(),
                             "industries": sig.loc[sig["valid"], "ind"].nunique(),
                             "industry_fallbacks": int(sig.loc[sig["valid"], "ind"].str.startswith("D").sum())}
                            for d, sig in signals.items() if d in set(rebal)]).fillna(0)
        coverage_all.append(cov)
        yr = cov.assign(year=pd.to_datetime(cov["decision_date"]).dt.year).groupby("year").mean(numeric_only=True)
        logger.info("%s coverage (avg names per monthly decision, by year):\n%s",
                    vname, yr.round(0).to_string())
        # per-rebalance basket detail (debug log + csv)
        bdump = []
        for d in rebal:
            sig = signals[d]
            top = sig[sig["rank"] <= a.top_n].sort_values("rank")
            logger.debug("%s %s basket=%d top%d: %s", vname, d.date(), int(sig["in_basket"].sum()),
                         a.top_n, ", ".join(f"{s}(pe {r.pe:.1f}, {value} {r.value:.2f}/{r.ind_med_value:.2f}, g {r.growth:+.0%}/"
                                            f"{r.ind_med_growth:+.0%}, ind {r.ind})"
                                            for s, r in top.iterrows()))
            bdump.append(sig[sig["in_basket"]].assign(decision_date=d.date()))
        pd.concat(bdump).rename_axis("symbol").reset_index().to_csv(
            os.path.join(run_dir, f"{vname}_baskets.csv"), index=False)

        logger.info("%s: simulating top %d…", vname, a.top_n)
        curve, trades, rlog, turn = sim.run(signals, rebal, checks, a.cash, a.top_n, "rank",
                                            names=names, ind_label=ind_label)
        trades.to_csv(os.path.join(run_dir, f"{vname}_trades.csv"), index=False)
        rlog.to_csv(os.path.join(run_dir, f"{vname}_rebalances.csv"), index=False)
        curves[f"{vname} top{a.top_n}"] = curve
        bcurve, _, _, _ = sim.run(signals, rebal, checks, a.cash, None, "all", detail=False)
        curves[f"{vname} whole basket EW"] = bcurve

        # own seed per variant: the draw does not depend on which others are run
        rng = np.random.default_rng(a.seed)
        rand_stats = []
        for k in range(a.random_runs):
            rc, _, _, _ = sim.run(signals, rebal, checks, a.cash, a.top_n, "random", rng=rng,
                                  detail=False)
            rand_stats.append(perf(rc, spy_curve))
            if (k + 1) % 25 == 0:
                logger.info("%s: random run %d/%d", vname, k + 1, a.random_runs)
        rs = pd.DataFrame(rand_stats)
        rs.to_csv(os.path.join(run_dir, f"{vname}_random_runs.csv"), index=False)

        p = perf(curve, spy_curve)
        years = (curve.index[-1] - curve.index[0]).days / 365.25
        row = {"strategy": f"{vname} top{a.top_n}", **p,
               "trades": len(trades), "turnover_per_yr": turn / 2 / curve.mean() / years,
               "avg_holdings": rlog["held"].mean() if len(rlog) else np.nan,
               "avg_basket": rlog["basket"].mean() if len(rlog) else np.nan}
        if len(rs):
            for mname in ("sharpe", "alpha_spy", "cagr"):
                row[f"{mname}_pctile_vs_random"] = float((rs[mname] < p[mname]).mean() * 100)
                row[f"random_median_{mname}"] = float(rs[mname].median())
        ta = trade_analysis(trades)
        fb = forward_return_buckets(signals, rebal, open_all.loc[test_start:], a.top_n)
        with open(os.path.join(run_dir, f"{vname}_trade_analysis.md"), "w") as f:
            f.write(f"# Trade analysis: {vname}, top {a.top_n}\n\n")
            for k, v in ta.items():
                f.write(f"## {k}\n\n{fmt_table(v)}\n\n")
            f.write("## Next-month excess return by selection group (vs EW of valid names)\n\n")
            f.write(fmt_table(fb) + "\n")
        fb.to_csv(os.path.join(run_dir, f"{vname}_selection_buckets.csv"))
        if ta:
            row["top10_pnl_share"] = float(ta["concentration"]["top10_pnl_share"].iloc[0])
            logger.info("%s trades overall:\n%s", vname, ta["overall"].to_string())
            logger.info("%s trades by exit reason:\n%s", vname, ta["by_exit_reason"].to_string())
        logger.info("%s next-month excess by group:\n%s", vname, fb.to_string())
        summary.append(row)
        summary.append({"strategy": f"{vname} whole basket EW", **perf(bcurve, spy_curve)})

    for k in ("SPY", "EW universe"):
        summary.append({"strategy": k, **perf(curves[k], spy_curve)})
    summ = pd.DataFrame(summary).set_index("strategy")
    summ.to_csv(os.path.join(run_dir, "summary.csv"))
    pd.concat(coverage_all).to_csv(os.path.join(run_dir, "coverage.csv"), index=False)
    eq = pd.DataFrame(curves)
    eq.to_csv(os.path.join(run_dir, "equity.csv"))
    yr = yearly(eq.dropna(how="all").ffill())
    yr.to_csv(os.path.join(run_dir, "yearly.csv"))

    with open(os.path.join(run_dir, "report.md"), "w") as f:
        f.write(f"# GARP rank rotation backtest ({stamp})\n\n")
        f.write(f"Test {test_start.date()} -> {D[-1].date()}; top {a.top_n}, monthly rebalance, "
                f"{a.exit_check} hard-exit checks, {a.cost_bps:g} bps/side; universe top "
                f"{a.pit_top} by $vol, price >= ${a.min_price:g}. Value measure: {value}"
                f"{f' (growth cap {a.peg_growth_cap:g})' if value == 'peg' else ''}. Hold rule: "
                f"{a.pe_hold_mult:g}x industry median; weekly P/E exit "
                f"{'off' if a.no_weekly_pe_exit else 'on'}.\n\n")
        f.write("Sharpe uses rf = 0 for every row. alpha_spy = annualized intercept of daily "
                "returns regressed on SPY (rf = 0); alpha_t = its t-stat.\n\n")
        f.write("## Summary\n\n" + fmt_table(summ.T) + "\n\n")
        f.write("## Calendar-year returns\n\n" + fmt_table(yr) + "\n")
    logger.info("SUMMARY:\n%s", summ[[c for c in ("cagr", "sharpe", "max_drawdown", "alpha_spy", "alpha_t",
                                                  "beta_spy", "info_ratio", "trades",
                                                  "sharpe_pctile_vs_random", "alpha_spy_pctile_vs_random")
                                       if c in summ]].round(3).to_string())
    logger.info("Calendar-year returns:\n%s", yr.round(3).to_string())
    return summ, yr


def comparison_table(summaries: Dict[str, pd.DataFrame], top_n: int) -> pd.DataFrame:
    """One row per (value, growth) top-N portfolio plus SPY, best Sharpe first."""
    cols = ["cagr", "sharpe", "alpha_spy", "alpha_t", "beta_spy", "max_drawdown",
            "sharpe_pctile_vs_random", "alpha_spy_pctile_vs_random", "top10_pnl_share"]
    rows = []
    for value, summ in summaries.items():
        for g in ("revenue", "eps"):
            name = f"{g}_growth top{top_n}"
            if name in summ.index:
                rows.append({"value": value, "growth": g, **summ.loc[name].reindex(cols)})
    out = pd.DataFrame(rows).sort_values("sharpe", ascending=False, kind="stable")
    spy = {"value": "SPY", "growth": "", **next(iter(summaries.values())).loc["SPY"].reindex(cols)}
    return pd.concat([out, pd.DataFrame([spy])], ignore_index=True).set_index(["value", "growth"])


def main(argv: Optional[List[str]] = None) -> int:
    global CACHE_DIR  # pylint: disable=global-statement
    a = parse_args(argv)
    CACHE_DIR = os.path.abspath(a.cache_dir)
    t0 = time.time()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(a.out_dir, f"garp_{stamp}" + (f"_{a.label}" if a.label else ""))
    os.makedirs(run_dir, exist_ok=True)
    setup_logging(run_dir)
    cfg = {k: v for k, v in vars(a).items() if k not in ("sec_user_agent", "cache_dir", "out_dir")}
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    logger.info("Run folder: %s", run_dir)
    logger.info("Config: %s", cfg)

    inp = load_inputs(a)
    inp.cik_mapping.to_csv(os.path.join(run_dir, "cik_mapping.csv"), index=False)
    inp.fund_coverage.to_csv(os.path.join(run_dir, "fundamentals_coverage.csv"), index=False)

    summaries = {}
    for value in a.value:
        # one measure: files directly in the run folder; several: a subfolder each
        out = os.path.join(run_dir, value) if len(a.value) > 1 else run_dir
        summaries[value], _ = run_measure(a, inp, value, out, stamp)
    comp = comparison_table(summaries, a.top_n)
    comp.to_csv(os.path.join(run_dir, "comparison.csv"))
    flat = comp.set_axis([" + ".join(filter(None, k)) for k in comp.index])
    with open(os.path.join(run_dir, "comparison.md"), "w") as f:
        f.write(f"# Top {a.top_n} portfolios, {a.test_start} to {a.end}\n\n{fmt_table(flat)}\n")
    logger.info("COMPARISON:\n%s", comp.round(3).to_string())
    logger.info("Done in %.0fs. Outputs in %s", time.time() - t0, run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
