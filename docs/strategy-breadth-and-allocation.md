# Strategy breadth, Turtle rules and weekly allocation, December 2026

Second round, after [strategy-research.md](strategy-research.md). Three
questions: does a wider set of strategies contain an edge over SPY, do the
Turtle rules, and does moving capital between strategies every week pay?

**Short answer: no reliable edge in any of the three.** Weekly allocation stays
at fixed weights by default. The other rules are recorded every week, so they
can be judged later on returns no backtest has seen.

## 1. A wide set of strategies

`app/research/strategy_library.py` adds 39 published strategies to the 17 in
the lab. With three fixed mixes that is 59 trials. Parameters come from the
sources; none was tuned. Sharpe ratios are above T-bills, costs 5 bps per side.

| Strategy | 2017 to 2026: CAGR / Sharpe / worst drawdown | 2007 to 2026 | Sharpe 2022 on |
|---|---|---|---|
| SPY | 14.2% / 0.69 / 34% | 10.3% / 0.52 / 55% | 0.44 |
| QQQ, 15% volatility target | 15.2% / 0.85 / 21% | 13.0% / 0.80 / 31% | 0.55 |
| QQQ above its 200-day average | 15.2% / 0.77 / 23% | 10.8% / 0.63 / 27% | 0.48 |
| SPY, 12% volatility target | 10.7% / 0.72 / 17% | 8.3% / 0.61 / 28% | 0.41 |
| Mix on dev: 75% rotation, 25% momentum | 11.2% / 0.69 / 22% | n/a | 0.61 |
| Live momentum, top 5 | 19.6% / 0.68 / 45% | n/a | 0.71 |
| Smooth momentum (Clenow), top 20 | 16.3% / 0.61 / 33% | n/a | 0.57 |
| ETF rotation | 7.8% / 0.58 / 19% | 7.3% / 0.63 / 19% | 0.37 |
| Adaptive asset allocation | 7.8% / 0.54 / 23% | 8.2% / 0.72 / 23% | 0.18 |
| 1-week reversal, top 20 | 13.9% / 0.51 / 60% | n/a | 0.27 |
| Low volatility, top 20 | 9.1% / 0.49 / 34% | n/a | 0.15 |
| 55-day breakout on stocks | 4.0% / 0.19 / 26% | n/a | 0.06 |
| Turn of the month | 3.0% / 0.11 / 13% | 0.4% / -0.08 / 30% | 0.03 |

- No alpha is significant since 2017 (best t 1.52). The Probability of Backtest
  Overfitting is 0.60, so the ranking says little about the future.
- The QQQ rules lead because QQQ did. Choosing QQQ is itself hindsight. The
  part that is not hindsight is modest: volatility targets cut the drawdown of
  both SPY and QQQ without lowering the Sharpe ratio.
- Most ideas with high turnover (dips, 1-week reversal, calendar effects) die
  at 20 bps per side.

Not tested, because the data or the accounts do not allow it: short selling
outside the Turtle runs, options, earnings surprises, value and quality,
intraday rules.

## 2. Turtle rules, 2020 to 2026

`app/research/turtle_lab.py` runs System 1 (20/10 days, skipping a breakout
after a winner), the same without the filter, System 2 (55/20) and a slower
100/50 version. It varies direction, units, risk per unit, stop, trend filter
and leverage, on SPY, 12 asset-class ETFs, 9 sector ETFs and S&P 500 stocks.

| Market | Variants | Beat SPY's return | Beat SPY's Sharpe | Median CAGR | Median drawdown |
|---|---|---|---|---|---|
| SPY | 40 | 0 | 0 | 4.0% | 12% |
| Asset-class ETFs | 40 | 0 | 0 | 3.3% | 27% |
| Sector ETFs | 40 | 0 | 3 | 0.4% | 35% |
| S&P 500 stocks | 40 | 0 | 0 | -8.4% | 68% |

SPY made 13.9% a year with a Sharpe of 0.61 and a 34% drawdown. The best
Turtle Sharpe is 0.75 (sectors, System 1, one unit); its gap to SPY has a 90%
interval of -0.44 to +0.67, and no sector version beats SPY from 2008 on. From
2008, 0 of 120 beat SPY's return and 4 beat its Sharpe, all on SPY itself.

An independent second implementation agrees exactly on SPY long only, and in
its conclusion elsewhere. With many markets and no leverage the account is
usually full, so results depend heavily on which signal is taken first: do not
read anything into a single multi-market figure, least of all for stocks.

## 3. Weekly allocation between strategies

`app/research/allocation_lab.py` decides weights at each week's last close from
earlier returns only, moves at most 20% of capital a week, and charges 5 bps on
every dollar sold and bought. Sharpe gap to fixed weights, full period:

| Rule | All, 2018 on | Families, 2018 on | Live pair, 2018 on | All ETF, 2008 on | ETF families, 2008 on |
|---|---|---|---|---|---|
| Inverse volatility, 63 days | +0.13 | +0.01 | -0.05 | -0.06 | -0.01 |
| Inverse volatility and Sharpe tilt | +0.15 | -0.02 | -0.06 | -0.06 | -0.03 |
| Sharpe tilt, 1 year | -0.02 | -0.03 | -0.03 | -0.03 | -0.03 |
| Best half by 6-month return | -0.15 | -0.18 | -0.13 | -0.14 | -0.33 |
| Best half by 3-month return | -0.24 | -0.44 | -0.11 | -0.23 | -0.43 |
| Equity curve above its average | -0.24 | -0.30 | -0.19 | -0.11 | -0.17 |
| Half capital in a 10% drawdown | -0.09 | -0.06 | -0.06 | -0.03 | -0.01 |

- **Moving money to recent winners lowered the Sharpe ratio in all five
  groups**, and in most the loss is outside the 90% interval. This is the usual
  form of "dynamic allocation" and it should not be switched on.
- Inverse volatility helped in one group of five. The interval of its gap
  includes zero (-0.12 to +0.44) and most of the gain goes at four times the
  cost.
- For the pair dev trades, no rule beat fixed weights over the full period.
- The rule that was best before 2022 beat fixed weights afterwards in one group
  of five.

## What the weekly evaluation does now

- `quant.allocation.RULES` is used by the lab and by the weekly evaluation, so
  what is backtested is what would run.
- `evaluation.allocation_rule` picks the rule; the default is `fixed`. The
  health check still cuts a strategy that falls clearly short of its backtest.
- Every week `strategy_evaluations.details` stores a score per strategy (one
  year Sharpe, pulled toward the average because a year measures it poorly) and
  the weights each rule would have set (`rule_weights`).
- `config/strategy_history.csv` holds backtest returns that stand in until a
  strategy has live returns. Live returns replace them from their first day.

To use a rule live, once its recorded results justify it:

```json
"evaluation": {
  "mode": "active",
  "allocation_rule": "inverse_vol_63",
  "limits": {"etf_rotation": {"min": 0.5, "max": 0.9}, "momentum_rank": {"min": 0.1, "max": 0.4}}
}
```

Without `limits` a rule can only take capital away, because a strategy's
configured weight is its maximum. A weight moves by at most 20% of itself a week.

## Limits of these tests

- The groups overlap and share the same years, so they are not five independent
  tests.
- "All" includes strategies nobody would trade; it tests the rule, not a
  portfolio.
- The lab limits capital moved per week, the live allocator limits the change
  of each weight. The live limit is the slower of the two.
- Turtle fills assume a stop order fills at its level or at the open, plus 5 bps.
