# GARP rank rotation: which P/E measure works best?

**Conclusion: do not trade this as it stands.** Smoothed earnings (`pe_3y`) with
EPS growth was the best of eight variants, but none beat SPY after adjusting for
risk. Every Sharpe ratio is below SPY's 0.85, and no alpha is statistically
significant (the largest t-stat is 0.37; about 2 is the usual bar).

## Setup

Each month, hold the 20 best-ranked stocks, equal weight. A stock qualifies when
its trailing growth is above its industry median and its valuation is below it.
PEG already contains growth, so there only the valuation test applies. Holdings
that stop qualifying are also sold after a weekly check. The universe is the
1,000 most-traded US common stocks at each date, delisted ones included and
financials excluded. Trades cost 5 basis points per side. The full rules are at
the top of `garp_rank_backtest.py`.

| Measure | Definition |
|:--|:--|
| `pe` | Price / last 12 months of EPS |
| `pe_3y` | Price / average yearly EPS over the last 3 years |
| `peg` | P/E / growth in percent, growth capped at 50% |
| `pe_rel` | P/E / the stock's own median P/E over the prior 3 years |

Growth is the last 12 months against the 12 months before, for revenue or for EPS.

## Results, July 1, 2016 to December 4, 2026

| Measure | Growth | Yearly return | Sharpe | Alpha vs SPY | Alpha t-stat | Beta | Max drawdown | Sharpe percentile vs random | Profit from top 10 trades |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| **`pe_3y`** | **EPS** | **15.4%** | **0.76** | **+1.5%** | **0.37** | **1.02** | **-44%** | **92** | **27%** |
| `pe_3y` | Revenue | 15.4% | 0.74 | +1.1% | 0.26 | 1.06 | -49% | 76 | 26% |
| `pe` | Revenue | 15.3% | 0.72 | +0.6% | 0.14 | 1.09 | -44% | 80 | 36% |
| `peg` | Revenue | 12.9% | 0.63 | -2.1% | -0.53 | 1.13 | -44% | 73 | 42% |
| `pe_rel` | Revenue | 12.5% | 0.60 | -2.9% | -0.69 | 1.18 | -39% | 65 | 39% |
| `peg` | EPS | 11.2% | 0.59 | -2.9% | -0.78 | 1.07 | -47% | 41 | 37% |
| `pe_rel` | EPS | 9.8% | 0.53 | -4.6% | -1.34 | 1.09 | -39% | 46 | 47% |
| `pe` | EPS | 9.1% | 0.51 | -4.8% | -1.33 | 1.07 | -44% | 13 | 46% |
| SPY | | 14.4% | 0.85 | | | 1.00 | -34% | | |

Sharpe and alpha use a risk-free rate of 0. "vs random" compares with 100
portfolios that pick 20 random qualifying stocks each month under the same rules.

## Reading the results

- Three variants returned about 1 point a year more than SPY, but with more
  volatility and deeper drawdowns, so their Sharpe ratios are lower.
- `pe_3y` with EPS growth beat 92% of the random portfolios on Sharpe. The
  ranking may help choose among qualifying stocks, but not enough to beat SPY.
- Smoothing matters most with EPS growth: Sharpe goes from 0.51 (`pe`) to 0.76.
- The best of eight variants on one period looks better than it is. Treat its
  lead as a hypothesis to test on other data, not as a finding.

## Known limits

- **The $5 minimum price uses split-adjusted prices.** This looks ahead: NVDA
  traded at $28 in February 2016, but its adjusted price is $0.68, so it is left
  out until about 2018. A check with unadjusted prices, for the 1,732 stocks
  where they were available, moved the best variant's Sharpe from 0.763 to 0.756.
  No variant beat SPY's Sharpe there either. The rule is unchanged here.
- 132 of the 2,112 stocks (123 of them delisted) could not be matched to SEC
  filings and 8 more had ambiguous names, so some failures may be missing.
- Industry codes are today's, not those of the time.
- `pe_rel` needs about half a year of history, so it held cash through 2016.

## Repeating it

```
python app/research/garp_rank_backtest.py --end 2026-12-04 \
    --value pe peg pe_3y pe_rel --growth revenue eps
```

This takes about 12 minutes on 4 cores with cached data and writes this table to
`comparison.csv` in the run folder. The first run downloads the data, which needs
Alpaca keys and an SEC contact (`--sec-user-agent`). A fresh download can differ
slightly from these numbers, because listings and ticker mappings change over time.
These results come from the data downloaded on December 5, 2026. Rerunning on that
data gave trade logs identical to the original runs for all eight variants.
