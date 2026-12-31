# GARP robustness study: results

**No version of the strategy shows statistically meaningful alpha.** We tested
192 versions from July 2016 to 4 December 2026, after estimated trading costs.
The best one has a t-statistic of 0.65. With this many tries it would need
about 2.6. None of the 192 has a higher Sharpe ratio than SPY.

This does not prove that the alpha is zero. Ten years is too short to detect
an edge as small as the one measured (see "What the data can show"). It does
mean there is no evidence here to trade on.

Script: `garp_robustness.py`. All 192 rows:
`data/garp_robustness_grid_2026-12-04.csv`.

## What was tested

The starting point is the best variant from `garp_rank_backtest.py`: price over
3-year average earnings (`pe_3y`) with EPS growth, top 20, month-end rebalance,
weekly exit checks. The study reproduces its published result exactly at 5 bps
per side: 15.4% a year, alpha t-statistic 0.37.

The grid combines:

| Choice | Values |
|---|---|
| Value measure | `pe`, `pe_3y`, `pe_rel`, `peg` |
| Growth measure | EPS, revenue |
| Portfolio size | 10, 20, 50 |
| Rebalance | every 2 weeks, monthly, quarterly, half-yearly |
| Exits between rebalances | weekly checks, none |

- **Start dates:** each version runs on 2 to 6 different rebalance calendars.
  Results are the average, so one lucky calendar cannot carry a version.
- **Costs:** half-spread by liquidity (2 to 16 bps at the open) plus market
  impact for a $100,000 account. This averages about 11 bps per side.
- **Sharpe and alpha** are measured above T-bills. The original script uses a
  zero rate, so its Sharpe ratios (0.76, and 0.85 for SPY) are higher than here.
- **t-statistics** use Newey-West errors, except in the many-tries test, which
  has its own bootstrap.

## Results against SPY

| | Return per year | Sharpe | Max drawdown | Alpha per year | t |
|---|---|---|---|---|---|
| SPY | 14.4% | 0.71 | -34% | | |
| Starting version, original calendar, 5 bps | 15.4% | 0.65 | -44% | +1.5% | 0.36 |
| Starting version, average calendar, estimated costs | 15.4% | 0.66 | -38% | +1.6% | 0.43 |
| Highest t: `pe_3y`, EPS, top 10, half-yearly, weekly exits | 12.9% | 0.67 | -26% | +2.1% | 0.65 |
| Average of all 192 versions | 11.8% | 0.51 | -41% | -2.1% | -0.62 |

The last row averages the statistics of the 192 versions. 30 of the 192 return
more than SPY, by taking more risk. 31 have positive alpha, and 8 have positive
alpha in both halves of the period.

## Allowing for the number of tries

The best of 192 versions looks good by luck alone. A block bootstrap
of the largest t-statistic in the grid (5,000 draws) measures how good.

| Test | Best t | t needed | Adjusted p |
|---|---|---|---|
| Average calendars, estimated costs | 0.64 | 2.61 | 0.85 |
| Original month-end calendar only | 0.62 | 2.84 | 0.92 |
| Zero costs | 0.78 | 2.61 | 0.80 |
| Fama-French five factors plus momentum | 1.11 | 2.82 | 0.74 |

Even without this adjustment, no version reaches p < 0.05. Zero costs do not
change the answer, so costs are not what hides an edge.

## Out of sample

**Split in two (before and after October 2021).** The ranking of versions in
one half says nothing about the other: rank correlation is 0.02.

| Picked as best in | Version | Alpha there | Alpha in the other half | Rank there |
|---|---|---|---|---|
| First half | `peg`, EPS, top 10, half-yearly, weekly exits | +3.3% | -2.6% | 120 of 192 |
| Second half | `pe`, revenue, top 20, 2 weeks, no weekly exits | +5.9% | -5.0% | 111 of 192 |

**Walk-forward (2020 to 2026).** Every January, pick the best version on past
data only and hold it for the year.

| 2020 to 2026 | Return per year | Sharpe | Alpha per year | t |
|---|---|---|---|---|
| Walk-forward | 9.6% | 0.39 | -2.4% | -0.47 |
| SPY | 14.1% | 0.62 | | |
| Starting version, for reference | 16.3% | 0.63 | +3.0% | 0.59 |

The starting version is not a fair out-of-sample result. It was chosen with
these years in view, and the walk-forward only picked something close to it
from 2023 on. Choosing by Sharpe instead of alpha gave the same picks.

## Portfolio size and costs

Alpha per year of the starting version (monthly, weekly exits):

| Cost per side | Top 10 | Top 20 | Top 50 |
|---|---|---|---|
| 0 bps | +2.9% | +2.5% | -0.3% |
| 5 bps | +2.5% | +2.1% | -0.6% |
| Estimated (about 11 bps) | +1.9% | +1.6% | -1.0% |
| 20 bps | +1.3% | +0.9% | -1.7% |
| 50 bps | -1.2% | -1.4% | -3.7% |

No cell has a t-statistic above 0.7. The strategy replaces its portfolio about
four times a year, so each extra 10 bps per side costs about 0.8% a year.

## Rebalance frequency

Alpha per year of the starting version by frequency, after estimated costs:

| Size | Exits | 2 weeks | Monthly | Quarterly | Half-yearly |
|---|---|---|---|---|---|
| 10 | weekly | +1.8% | +1.9% | +2.2% | +2.1% |
| 10 | none | +1.4% | -0.2% | -0.4% | +0.6% |
| 20 | weekly | +0.6% | +1.6% | +1.8% | +1.0% |
| 20 | none | -0.1% | -0.5% | -1.2% | -1.4% |
| 50 | weekly | -2.1% | -1.0% | -0.6% | -0.8% |
| 50 | none | -2.5% | -2.2% | -1.8% | -1.0% |

The largest t-statistic here is 0.65. Weekly exits leave cash idle until the next
rebalance: at half-yearly rebalancing only 67% to 74% is invested.

## The one encouraging sign

The top-20 ranking does better than random picks from the same basket under
the same rules (200 random portfolios per size):

| Size | Alpha | Random median | Percentile, full | First half | Second half |
|---|---|---|---|---|---|
| 10 | +1.9% | -2.2% | 94 | 76 | 95 |
| 20 | +1.6% | -1.7% | 97 | 89 | 91 |
| 50 | -1.0% | -1.2% | 56 | 76 | 28 |

So the ranking may carry some information within the basket. The basket itself
lags SPY, and the two roughly cancel. This is weak evidence: the version was
chosen because it had looked best, and the percentiles do not adjust for that.

## What the data can show

The starting version moves about 12% a year independently of SPY. Over 10.4
years, that means only an alpha of about 7.4% a year or more would reach t = 2.
At the measured 1.6%, it would take roughly 220 years. More backtesting on
this data will not settle whether a small edge exists.

## Limits

- **One period.** Prices start in 2016, so all tests share the same decade of
  strong large growth stocks.
- **No clean holdout.** The value measures were compared on these years before
  this study. The walk-forward removes the choice of version, not the choice of
  what to put in the grid.
- **Spreads are assumed**, not measured. The flat cost levels bracket them.
- **Missing companies.** 140 of 2,112 stocks, mostly delisted, could not be
  matched to SEC filings and are never bought.
- **Price filter.** The $5 minimum uses split-adjusted prices, which wrongly
  drops some stocks that split later, such as NVDA before 2018.
- **Fractional shares** are assumed.
- **Factor data** ends 30 October 2026. The T-bill rate is carried forward from
  there.

## Recommendation

Do not trade this strategy, and do not tune it further on this data. The
ranking result is the only part worth following up, and it needs
other data: years before 2016, or a paper-traded record from here on.

## Reproduce

Needs the caches written by `garp_rank_backtest.py` and two files from Ken
French's data library, unzipped into one folder: the daily five-factor (2x3)
and daily momentum CSVs. Takes 2 to 3 minutes on four cores.

    python app/research/garp_robustness.py --end 2026-12-04 --factors-dir ff/ --out out/
