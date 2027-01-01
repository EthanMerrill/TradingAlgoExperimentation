#!/usr/bin/env python3
"""Unit tests for the GARP rank research script (no network, synthetic data)."""
import argparse
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'app'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'app', 'research'))

import garp_rank_backtest as garp  # noqa: E402

QUARTER_ENDS = pd.date_range("2013-03-31", periods=16, freq="QE")


def _events(eps_growth, ttm_eps, eps_3y, filed="2020-01-10"):
    return pd.DataFrame([{"filed": pd.Timestamp(filed), "last_end": pd.Timestamp("2019-12-31"),
                          "ttm_eps": ttm_eps, "eps_growth": eps_growth, "rev_growth": eps_growth,
                          "ttm_rev": 1.0, "eps_3y_avg": eps_3y}])


def _signals(value, filed="2020-01-10", day="2020-02-03"):
    """Four same-industry stocks at $100. CHEAP has high growth and high TTM EPS,
    SMOOTH has high growth and a high 3-year average EPS but a weak last year."""
    d = pd.Timestamp(day)
    fund = {"CHEAP": _events(0.30, 10.0, 2.0, filed), "SMOOTH": _events(0.40, 2.0, 10.0, filed),
            "SLOW": _events(0.01, 5.0, 5.0, filed), "SLOWER": _events(0.00, 4.0, 4.0, filed)}
    syms = list(fund)
    return garp.build_signal_frames(
        [d], pd.DataFrame(True, index=[d], columns=syms), pd.DataFrame(100.0, index=[d], columns=syms),
        fund, {}, {s: 3570 for s in syms}, "eps_growth", 2, True, value)[d]


class TestFundamentals(unittest.TestCase):
    def test_first_filed_value_wins_and_q4_is_derived(self):
        facts = []
        for q, val in enumerate([1.0, 2.0, 3.0]):
            end = pd.Timestamp("2015-03-31") + pd.offsets.QuarterEnd(q)
            start = end - pd.offsets.QuarterEnd(1) + pd.Timedelta(days=1)
            facts.append(("eps", 0, str(start.date()), str(end.date()), val,
                          str((end + pd.Timedelta(days=30)).date())))
            facts.append(("eps", 0, str(start.date()), str(end.date()), 99.0, "2016-06-01"))  # restated
        facts.append(("eps", 0, "2015-01-01", "2015-12-31", 10.0, "2016-02-15"))
        q = garp.quarterly_table({"facts": facts}, [])
        self.assertEqual(list(q["eps"]), [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(q["eps_filed"].iloc[-1], pd.Timestamp("2016-02-15"))

    def test_ttm_growth_and_three_year_average(self):
        q = pd.DataFrame({"end": QUARTER_ENDS[:12], "eps": [1.0] * 8 + [2.0] * 4,
                          "eps_filed": QUARTER_ENDS[:12] + pd.Timedelta(days=30)})
        last = garp.ttm_events(q, []).iloc[-1]
        self.assertAlmostEqual(last["ttm_eps"], 8.0)
        self.assertAlmostEqual(last["eps_growth"], 1.0)
        self.assertAlmostEqual(last["eps_3y_avg"], 16.0 / 3)

    def test_ttm_eps_is_restated_for_a_split(self):
        q = pd.DataFrame({"end": QUARTER_ENDS[:4], "eps": [2.0, 2.0, 2.0, 1.0],
                          "eps_filed": QUARTER_ENDS[:4] + pd.Timedelta(days=30)})
        ev = garp.ttm_events(q, [(pd.Timestamp("2013-12-01"), 2.0)])    # 2:1 before the last filing
        self.assertAlmostEqual(ev["ttm_eps"].iloc[-1], 4.0)


class TestSignals(unittest.TestCase):
    def test_value_measure_decides_the_basket(self):
        pe, pe_3y = _signals("pe"), _signals("pe_3y")
        self.assertEqual(list(pe.index[pe["in_basket"]]), ["CHEAP"])
        self.assertEqual(list(pe_3y.index[pe_3y["in_basket"]]), ["SMOOTH"])
        self.assertAlmostEqual(pe_3y.loc["SMOOTH", "value"], 10.0)

    def test_filing_is_not_used_on_its_own_filing_date(self):
        same_day = _signals("pe", filed="2020-02-03")
        self.assertEqual(set(same_day["status"]), {"no_fundamentals"})


class TestCache(unittest.TestCase):
    def test_no_user_agent_needed_when_cached_but_required_to_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "x.pkl.gz")
            garp.SEC.save({"a": 1}, path)
            sec = garp.SEC(None, fresh_after=datetime(2020, 1, 1))
            self.assertEqual(sec.get_json("https://example.invalid", path), {"a": 1})
            os.utime(path, (0, 0))      # written before the backtest end date: stale
            with self.assertRaises(garp.MissingUserAgent):
                sec.get_json("https://example.invalid", path)


class TestEndToEnd(unittest.TestCase):
    """main() on made-up inputs: options, output files and repeatability."""

    @staticmethod
    def _inputs(_args) -> garp.Inputs:
        rng = np.random.default_rng(3)
        idx = pd.bdate_range("2020-01-01", "2020-12-31")
        syms = [f"S{i:02d}" for i in range(24)]
        steps = rng.normal(0.0005, 0.01, (len(idx), len(syms) + 1))
        close = pd.DataFrame(50 * np.exp(np.cumsum(steps, axis=0)), index=idx, columns=syms + ["SPY"])
        fund = {s: _events(rng.uniform(0.0, 0.6), rng.uniform(1, 6), rng.uniform(1, 6), "2019-12-01")
                .assign(last_end=pd.Timestamp("2020-11-30")) for s in syms}
        return garp.Inputs(
            open_all=close.shift(1).bfill(), close_all=close, fund=fund, splits={},
            member=pd.DataFrame(True, index=idx, columns=syms), sic={s: 3570 for s in syms},
            raw_close=close[syms], names={}, cik_mapping=pd.DataFrame(), fund_coverage=pd.DataFrame())

    def _run(self, tmp, *extra):
        argv = ["--test-start", "2020-01-01", "--end", "2020-12-31", "--top-n", "3",
                "--random-runs", "4", "--cache-dir", tmp, "--out-dir", tmp, *extra]
        before = set(os.listdir(tmp))
        with mock.patch.object(garp, "load_inputs", self._inputs), \
                mock.patch.object(garp, "setup_logging"), \
                mock.patch.object(garp, "CACHE_DIR", garp.CACHE_DIR):
            self.assertEqual(garp.main(argv), 0)
        run, = set(os.listdir(tmp)) - before
        return os.path.join(tmp, run)

    def test_several_measures_match_a_single_measure_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            both = self._run(tmp, "--value", "pe", "pe_3y", "--label", "both")
            one = self._run(tmp, "--value", "pe_3y", "--growth", "eps", "--label", "one")
            a = pd.read_csv(os.path.join(both, "comparison.csv")).set_index(["value", "growth"])
            b = pd.read_csv(os.path.join(one, "comparison.csv")).set_index(["value", "growth"])
            self.assertEqual(len(a), 5)     # 2 measures x 2 growth types + SPY
            pd.testing.assert_series_equal(a.loc[("pe_3y", "eps")], b.loc[("pe_3y", "eps")])
            self.assertTrue(os.path.exists(os.path.join(both, "pe_3y", "eps_growth_trades.csv")))
            self.assertTrue(os.path.exists(os.path.join(one, "eps_growth_trades.csv")))
            with open(os.path.join(one, "config.json"), encoding="utf-8") as f:
                self.assertEqual(json.load(f)["end"], "2020-12-31")

    def test_parse_args_records_the_end_date(self):
        args = garp.parse_args([])
        self.assertIsInstance(args, argparse.Namespace)
        self.assertRegex(args.end, r"^\d{4}-\d\d-\d\d$")


if __name__ == "__main__":
    unittest.main()
