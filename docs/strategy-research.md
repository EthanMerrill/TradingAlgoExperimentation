# Strategy research, December 2026

What was tested, what held up, and why the dev account's mix changed. Rerun
with `app/research/strategy_lab.py`; add new ideas there before trading them.

## Findings

1. **The per-stock RSI search has no measurable edge.** On 250 stocks chosen as
   of 2021-12-31, walk-forward from June 2022 to December 2026, it made 3.6% a
   year against 15.5% for SPY and 4.2% for T-bills. Choosing the best parameters
   did no better than choosing them at random (55th percentile). The selected
   parameters won 76.5% of trades in sample and 54.9% out of sample, with
   almost no correlation between the two.
2. **No rule shows a proven edge over SPY.** Seventeen variants of known
   strategies, plus mixes of them, were run on the S&P 500 with point-in-time
   membership. The best alpha t-statistic over the full period is 0.93. The
   Probability of Backtest Overfitting is 0.63, so past winners are a poor
   guide to future ones.
3. **The live momentum ranking is the best stock rule, and unproven.** Against
   shuffled rankings it is at the 53rd percentile for 2017 to 2021 and the 95th
   from 2022. The later years had already been studied when the rule was
   chosen. It fell 45% at its worst.
4. **Dip buying (RSI 2) dies on costs.** At 10 bps per side its Sharpe ratio is
   about zero or negative.
5. **ETF rotation earns less than SPY with much smaller losses.** From June 2007
   it made 7.3% a year with a worst fall of 19%, against 10.3% and 55% for SPY.
   Its advantage comes mostly from 2008.

## Results

CAGR / Sharpe above T-bills / worst drawdown, after 5 bps per side.

| Rule | 2017 to 2021 | 2022 to 2026 | Full |
|---|---|---|---|
| SPY | 18.2% / 0.93 / 34% | 10.5% / 0.44 / 25% | 14.2% / 0.69 / 34% |
| Momentum rank, top 5 (live) | 15.4% / 0.65 / 36% | 23.8% / 0.71 / 45% | 19.6% / 0.68 / 45% |
| Momentum rank, top 20 | 14.3% / 0.66 / 39% | 18.0% / 0.61 / 38% | 16.1% / 0.63 / 39% |
| Dual momentum | 11.6% / 0.76 / 23% | 9.3% / 0.44 / 17% | 10.4% / 0.60 / 23% |
| Asset-class trend | 4.8% / 0.71 / 14% | 4.3% / 0.10 / 5% | 4.5% / 0.40 / 14% |
| ETF rotation (half each) | 8.5% / 0.77 / 19% | 7.1% / 0.37 / 10% | 7.8% / 0.58 / 19% |
| 75% rotation, 25% momentum top 5 | 10.6% / 0.78 / 22% | 11.8% / 0.61 / 19% | 11.2% / 0.69 / 22% |

Old dev mix against the new one, June 2022 to December 2026:

| Mix | CAGR | Sharpe above T-bills | Worst drawdown |
|---|---|---|---|
| 75% RSI, 25% momentum (old) | 11.2% | 0.49 | 20% |
| 75% ETF rotation, 25% momentum (new) | 14.7% | 0.77 | 19% |
| SPY | 15.4% | 0.69 | 19% |

The 90% interval of the Sharpe difference between the mixes is -0.23 to +0.79,
so the improvement is likely (83% in a bootstrap) but not established.

## Decision

Dev moves from RSI to ETF rotation because RSI took stock-market risk for less
than the T-bill return. Momentum keeps its 25%. QA keeps the old mix, which
makes it the control group. Nothing here justifies real money yet.

A read-only dry run on 2026-12-30 with the dev account's real data built both
plans without errors. Whole-share rounding left about 2% of the rotation budget
uninvested at an equity of $6,883.

## Protocol

- Textbook parameters; nothing optimized. Every variant counts as a trial.
- Decide at the close, trade at the next open, 5 bps per side (10 and 20 as a
  stress test).
- Periodic rules run on five different decision days and are averaged.
- Shuffled scores: each stock gets another stock's score history, which keeps
  turnover and holding count and removes only the information.

## Known limits

- The live momentum universe also contains mid caps; this test is S&P 500 only.
- Stocks that stopped trading leave at their last price, which is optimistic
  for bankruptcies such as SIVB.
- The RSI test sample has few delisted names, which favours RSI.
- Mixes assume free daily rebalancing between strategies.
- Rotation has no entry in `config/strategy_expectations.json`. It mostly
  resizes holdings, so per-trade figures do not describe it; judge it on its
  daily returns in `strategy_daily_performance`.

## Sources

- Jegadeesh and Titman (1993), Returns to Buying Winners and Selling Losers
- Faber (2007), A Quantitative Approach to Tactical Asset Allocation
- Moskowitz, Ooi and Pedersen (2012), Time Series Momentum
- Antonacci (2014), Dual Momentum Investing
- [Bailey and Lopez de Prado (2014), The Deflated Sharpe Ratio](https://papers.ssrn.com/abstract=2460551)
- [Bailey et al. (2015), The Probability of Backtest Overfitting](https://papers.ssrn.com/abstract=2326253)
- S&P 500 membership: https://github.com/fja05680/sp500
