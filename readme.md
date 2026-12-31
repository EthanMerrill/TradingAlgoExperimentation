# Trading Algorithm

A **multi-strategy** trading framework for US common stocks, with a Postgres
storage backend, walk-forward validation, short-selling support, and an
intraday bar-loop engine. Ships with an RSI mean-reversion
strategy; new strategies plug in via a registry.

## Architecture Overview

```
app/
├── main.py                 Trading cycle orchestrator and command line
├── workers.py              Long-running loops: daily schedule, bar loop, portfolio rebalances
├── session_recorder.py     Saves each session and the per-strategy performance rows
├── config.py               Every setting, declared once (see config_schema.py)
├── data_provider.py        Alpaca API: bars, positions, orders, tradable universe
├── quant/                  Signals, weighting rules and simulator shared by research and live
├── strategies/             Strategy classes and registry (RSI, momentum rank, ETF rotation, ...)
├── trading_engine.py       Orders, protective exits, strategy dispatch
├── execution/              Position sizing, drawdown control, portfolio rebalancing
├── evaluation/             Live-versus-research monitor, weight allocator, performance statistics
├── risk.py                 Blocks or scales new entries (daily loss, drawdown, manual halt)
├── positions.py            Position book reconciled with the broker
├── optimizer.py, walk_forward.py, zscore.py   Per-symbol parameter search and its validation
├── bar_engine.py           Intraday strategies
├── health_server.py        Health check and dashboard
├── storage/                Postgres persistence
└── research/               Studies; strategy_lab.py is the entry point for new ideas
```

### From idea to live

1. Write the rule as a pure function in `app/quant` and add a variant to
   `app/research/strategy_lab.py` before looking at results.
2. Run the lab on a point-in-time panel. It charges costs, measures against
   T-bills and SPY, compares with shuffled scores, and counts every variant
   tried. Results so far: [strategies](docs/strategy-research.md), [breadth, Turtle rules and allocation](docs/strategy-breadth-and-allocation.md).
3. Put the live strategy in `app/strategies`, calling the same function, and
   add it to `strategies.enabled` with an allocation.
4. Record what research expects in `config/strategy_expectations.json`. Once a
   week the evaluation compares live trades with it (`strategy_evaluations`
   table, `/api/evaluation`). In the default `shadow` mode it only records a
   recommended weight; in `active` mode it can cut a strategy's capital, by at
   most a fifth a week.

### Key Improvements Over Legacy Code

- **Modern Alpaca SDK** (`alpaca-py`) with async/await patterns
- **Vectorized backtesting** — replaced Backtrader, much faster
- **Multi-strategy framework** — strategy registry, config-driven enablement, per-strategy capital allocation
- **Intraday bar-loop engine** — strategies can trade on intraday bars with session-close exits
- **Strategy-tagged positions** — every position records its owning strategy (visible in the dashboard)
- **Postgres storage** — backtest results, positions, orders & metadata persisted to Postgres
- **Walk-forward validation** — IS/OOS window evaluation to reduce overfitting
- **Short selling** — RSI-based short signals with leverage caps
- **Cross-symbol Z-scores** — composite ranking across alpha, Sharpe, and Calmar
- **Type hints throughout**, comprehensive logging, modular design

---

## Setup

### Prerequisites

- **Python 3.13+**
- **Alpaca API keys** — free paper trading at [alpaca.markets](https://alpaca.markets)

### 1. Create & activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Set environment variables

Create a `.env` file in the project root:

```bash
# Required — environment & Alpaca keys
export ENVIRONMENT=dev
export ALPACA_DEV_PAPER_KEY=your_paper_key
export ALPACA_DEV_PAPER_SECRET=your_paper_secret

# Required — Postgres connection string (data persistence)
export DATABASE_URL=postgresql://user:password@host:5432/dbname

# Optional — container lifecycle & health
export KEEP_ALIVE=true       # keep container alive after cycle
export HEALTH_PORT=8080      # health check server port

# Optional — failure alerts (see "Failure alerts")
export ALERT_URL=            # Slack/Discord webhook or ntfy topic
export ALERT_HEARTBEAT_URL=  # outside monitor to ping while healthy
```

### Paper or live

`LIVE_TRADING` is the only switch between paper and real money. Unset or
`false` means paper. `true` trades real money, and the app refuses to start with
it unless `ENVIRONMENT=prod`. The API keys, the Alpaca endpoint, the logs,
`/health` and the dashboard badge all follow it. It is read at startup.

| Account | Key Variable | Secret Variable |
|-------------|-------------|-----------------|
| `dev` | `ALPACA_DEV_PAPER_KEY` | `ALPACA_DEV_PAPER_SECRET` |
| `qa` | `ALPACA_QA_PAPER_KEY` | `ALPACA_QA_PAPER_SECRET` |
| `prod`, paper | `ALPACA_QA_PAPER_KEY` | `ALPACA_QA_PAPER_SECRET` |
| `prod`, `LIVE_TRADING=true` | `ALPACA_LIVE_KEY` | `ALPACA_LIVE_SECRET` |

---

## Usage

```bash
cd app
python main.py
```

### CLI Options

| Flag | Description |
|------|-------------|
| `--dry-run` | Analysis only — no orders placed |
| `--test-mode` | Limited stock universe for fast validation |
| `--force-backtest` | Force new backtests (ignore 24h cache) |
| `--log-level DEBUG` | Verbose logging |

```bash
python main.py --test-mode --dry-run --log-level DEBUG
```

### Makefile

```bash
make run           # python app/main.py
make test          # run full test suite
make install       # pip install -r requirements.txt
make lint          # flake8
make clean         # remove caches & logs
make docker-build  # build Docker image
make docker-run    # run in Docker
```

### Re-running the Trading Cycle (KEEP_ALIVE mode)

When running in a container with `KEEP_ALIVE=true`, the health/dashboard server stays
alive after the initial cycle completes. Cron jobs or schedulers should **not** spawn a
new `python app/main.py` process — that would fail with `Address already in use`
because the server port is already bound.

Instead, trigger a new cycle via HTTP:

```bash
# Trigger a new trading cycle (use cached backtest results)
curl -X POST -u admin:$DASHBOARD_PASSWORD http://localhost:8080/api/run-cycle

# Force fresh backtests (skip 24h cache)
curl -X POST -u admin:$DASHBOARD_PASSWORD "http://localhost:8080/api/run-cycle?force_backtest=true"

# Dry run only (analysis, no orders)
curl -X POST -u admin:$DASHBOARD_PASSWORD "http://localhost:8080/api/run-cycle?dry_run=true"

# Test mode with limited universe
curl -X POST -u admin:$DASHBOARD_PASSWORD "http://localhost:8080/api/run-cycle?test_mode=true"
```

The endpoint returns `200` on success, or `409` if a cycle is already in progress.

The dashboard has two tabs:

- **Positions** — the strategy-tagged positions table (all/open/closed, live Alpaca prices, unrealized P&L).
- **Database** — a read-only table browser (requires `storage_backend: "postgres"`):
  pick a table, page through rows, refresh. Backed by `GET /api/db/tables` and
  `GET /api/db/table/<name>?limit=&offset=` (auth required, SELECT-only,
  allowlist-validated table names). Scripts can read these two endpoints, and
  nothing else, with `Authorization: Bearer $DASHBOARD_READ_TOKEN`.

Check cycle status and last-run results at `GET /health` (no auth required):

```bash
curl http://localhost:8080/health
```

Example cron entry (weekdays, one hour after market open):

```
30 10 * * 1-5 curl -X POST -u admin:$DASHBOARD_PASSWORD http://localhost:8080/api/run-cycle
```

---

## Running Tests

### Prerequisites

1. Activate your virtual environment: `source .venv/bin/activate`
2. Install requirements: `pip install -r requirements.txt`
3. Set up environment variables (create `.env` file with required API keys)

### Run All Tests

```bash
# via pytest
python -m pytest tests/ -v

```

### Run Specific Tests

```bash
# Single file via pytest
python -m pytest tests/test_strategy.py -v


# Run individual file directly
python tests/test_positions_manager.py
```

### Test Suites

| Test File | Coverage |
|-----------|----------|
| `test_postgres_storage.py` | Postgres backend — all 9 StorageBackend methods, date parsing, ABC compliance |
| `test_config.py` | Config loading, env vars, multi-environment, invalid JSON |
| `test_data_provider.py` | Alpaca API — bars, positions, orders, snapshots, technical indicators |
| `test_strategy.py` | RSI backtesting, BacktestResult, signal generation, parameter optimization |
| `test_strategies_framework.py` | Strategy registry, Strategy ABC, generic optimizer path, RSI parity after the move |
| `test_trading_engine.py` | Order placement, position sizing, OCO orders, dry-run mode, short selling |
| `test_engine_multistrategy.py` | Strategy-aware dispatch, cross-strategy symbol dedup, per-strategy capital allocation, position tagging |
| `test_alerts.py` | Failure alerts — what counts as a problem, repeats, delivery formats, heartbeat |
| `test_bar_engine.py` | Intraday bar-loop engine — timeframe parsing, intraday position lifecycle, RTH timing, session-close exits |
| `test_positions_manager.py` | Position reconciliation (cloud ↔ broker), open/close logic, enrichment |
| `test_positions_reconcile_regression.py` | Regression tests — reconciliation always returns a list |
| `test_utils.py` | Trading calendar, logging, date parsing |
| `test_main.py` | Full orchestration — backtest → filter → trade → save cycle |
| `test_integration.py` | End-to-end data flow, error handling, risk management |
| `test_order_integration.py` | **Live Alpaca paper-trading** — order placement, cancellation, liquidation, storage validation |

### Order Integration Tests (`test_order_integration.py`)

These tests connect to the **dev Alpaca paper trading** account and validate the
production order-placement code paths (`TradingEngine.place_buy_order()`,
`TradingEngine.place_market_sell_order()`) against Alpaca's API ground truth.

**Prerequisites:**

```bash
export ALPACA_DEV_PAPER_KEY=your_dev_paper_key
export ALPACA_DEV_PAPER_SECRET=your_dev_paper_secret
# Optional: override the test symbol (default: F — Ford, ~$12)
export TEST_SYMBOL=F
```

**Run:**

```bash
# Via make (auto-loads credentials from .env if present)
make test-integration

# Or manually
export $(grep -v '^#' .env | grep ALPACA_DEV_PAPER | xargs)
.venv/bin/python -m pytest tests/test_order_integration.py -v
```

Tests are automatically skipped when credentials are missing.

| Test Class | What It Validates |
|-----------|-------------------|
| `TestAlpacaConnectivity` | Paper trading client reaches Alpaca; account fields present |
| `TestPlaceBuyOrder` | `engine.place_buy_order()` → order visible in Alpaca; cleanup via cancel or `place_market_sell_order()` liquidation |
| `TestFullOrderLifecycle` | Self-contained end-to-end: place → verify → cleanup |
| `TestStorageValidation` | Spies on `open_position()` to capture the `Position` object, then cross-validates against Alpaca's order API, positions API, and `normalize_position_for_save()` output (all `POSITION_FIELDS` present) |

**Design:**

- 1 share per order on `F` (or `$TEST_SYMBOL`) — minimal paper account impact
- All tests clean up after themselves (cancel unfilled orders, liquidate filled positions)
- Handles variable order statuses based on market open/closed
- Not part of `make test` — intended for explicit CI or manual runs

### Test Features

- **Mocking & Patching** — All tests mock external dependencies (Alpaca API, Postgres, filesystem, network) to keep units isolated
- **Realistic Data Generation** — Historical prices, RSI values, portfolio metrics, market snapshots, backtest results
- **Error Scenarios** — API failures, timeouts, invalid inputs, missing config, filesystem errors, network issues
- **Edge Cases** — Empty datasets, insufficient history, invalid symbols, market holidays, after-hours trading

### Adding New Tests

1. Create `test_<module_name>.py` for new modules
2. Add test cases for new functions and classes
3. Include error handling tests for new code paths
4. Update integration tests if the change affects system workflow
5. Mock external dependencies to keep tests isolated

### Test Best Practices

- Use descriptive test method names with docstrings
- Mock all external dependencies
- Test both success and failure scenarios
- Use `setUp`/`tearDown` for common fixtures
- Assert specific expected values, not just truthy/falsy
- Test edge cases and boundary conditions
- Keep tests focused on a single functionality
- Use `subTest` for parametrized testing

### Troubleshooting

| Issue | Fix |
|-------|-----|
| Import errors | Install requirements and check Python path |
| Mock failures | Ensure mock patches match actual module structure |
| Assertion errors | Check expected vs actual values in test output |
| Environment issues | Verify virtual environment activation |
| Path issues | Run tests from project root directory |

For debugging: use `python -m pytest -v` for verbose output, run individual test methods with `python -m unittest test_module.TestClass.test_method`, or insert `import pdb; pdb.set_trace()` to drop into a debugger.

---

## Strategy Details

### Multi-Strategy Framework

Strategies implement the `Strategy` ABC (`app/strategies/base.py`) and
self-register under a unique `name` in `app/strategies/registry.py`. Enable and
allocate capital via the `strategies` config section (see below). The default
config runs only `rsi_mean_reversion`, preserving the original behavior.

Each strategy declares an **execution style**:

| Style | Description | Trading path |
|-------|-------------|--------------|
| `session` | Evaluated once per daily cycle (e.g. RSI cross signals) | `TradingEngine.execute_trading_session` |
| `bar_loop` | Evaluated repeatedly on intraday bars during RTH; positions force-closed at session end | `BarLoopEngine` (started in keep-alive mode) |

To add a strategy: implement the ABC (`backtest`, `get_param_grid`, optionally
`evaluate_live_signals` / `optimize` / `prepare` / `warmup_days`), register it,
add it to `config.strategies.enabled` with an allocation weight, and add tests.
The optimizer, walk-forward, storage, engine dispatch, and dashboard pick it up
automatically.

### RSI Strategy (`rsi_mean_reversion`)

- **Entry (long)**: RSI crosses below the optimized lower threshold
- **Entry (short)**: RSI crosses above the optimized upper threshold
- **Exit signals**:
  - RSI crosses above/below the opposite threshold
  - Maximum holding period reached
  - Stop-loss triggered (configurable %)
  - Take-profit / cover target triggered (configurable %)

### Optimization

- Grid search per strategy (RSI: periods, lower bounds, upper bounds)
- Optional two-stage optimization (coarse + fine tuning)
- Walk-forward validation splits data into IS/OOS windows
- Evaluates on alpha (excess return vs buy-and-hold), win rate, Sharpe, Calmar
- Cross-symbol Z-score composite ranking

### Risk Management

- Maximum positions: 10 (default)
- Maximum new positions per day: 2 (default)
- Position sizing: 10% of equity each (default)
- **Per-strategy capital allocation** — each strategy's new notional is capped
  by its allocation weight × equity (see `strategies.allocation`)
- Minimum cash reserve: 10% (default)
- Stop-loss: 5% (default)
- Take-profit: 15% (default)
- Max hold days: 30 (default)
- Short selling with leverage cap (`max_short_long_ratio`: 0.30 default)

### Failure alerts

`app/alerts.py` checks once a minute and sends a message when:

| Alert | Sent when |
|-------|-----------|
| Trading halted | New buys are blocked: drawdown, daily loss, manual halt, account status, or no broker or database answer for 15 minutes |
| Exit keeps failing | A sale or stop update has been failing, or a close order has gone unfilled, for 5 minutes |
| Rebalance skipped | A rebalance kept failing until its noon deadline |
| Cycle missed, failed or stuck | The `SCHEDULE_TIME` run did not start within 15 minutes on a trading day, ended in an error, or has run for 3 hours |

Each problem is sent once, again when it widens, and once more when it is over.
Halts, failed cycles and stuck daily exits are repeated every 24 hours. The app
also sends "Alerts are on" at every start. What was already sent is kept in
memory, so a restart repeats a problem that is still there.

Set `ALERT_URL` to turn alerts on: a Slack or Discord incoming webhook, or an
ntfy topic. Messages can include the account's equity, and anyone who knows an
ntfy.sh topic name can read it, so use a long random one.

The app cannot report that it is down. For that, set `ALERT_HEARTBEAT_URL` to a
check at an outside monitor such as healthchecks.io (period 5 minutes, grace 10
minutes). The pings also stop while alerts cannot be delivered. `KEEP_ALIVE`
must be on for both; dry runs send nothing.

---

## Configuration

All parameters live in `config/{dev,qa,prod}.json`:

### Trading

| Parameter | Default | Description |
|-----------|---------|-------------|
| `max_positions` | 10 | Maximum total positions |
| `max_new_positions` | 2 | Max new positions per day |
| `position_size_pct` | 0.1 | Position size as % of equity |
| `min_cash_pct` | 0.1 | Minimum cash reserve |
| `stop_loss_pct` | 0.05 | Stop-loss percentage |
| `take_profit_pct` | 0.15 | Take-profit percentage |
| `max_hold_days` | 15–30 | Maximum holding period |
| `min_win_rate` | 0.7–0.8 | Minimum backtest win rate |
| `enable_short_selling` | `true`/`false` | Enable short selling |
| `max_short_long_ratio` | 0.3 | Max short notional / equity |

### Backtesting

| Parameter | Default | Description |
|-----------|---------|-------------|
| `init_cash` | 10000 | Initial cash for backtest |
| `months` | 6–12 | Lookback period |

### Strategies (multi-strategy)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `enabled` | `["rsi_mean_reversion"]` | Ordered list of strategy registry keys to run each cycle |
| `allocation` | `{"rsi_mean_reversion": 1.0}` | Per-strategy capital weights (normalized to 1.0; unweighted enabled strategies split the remainder; absent → even split) |

```jsonc
"strategies": {
  "enabled": ["rsi_mean_reversion", "rvol_orb"],
  "allocation": { "rsi_mean_reversion": 0.7, "rvol_orb": 0.3 }
}
```

### RSI Optimization

| Parameter | Description |
|-----------|-------------|
| `fine_tuning_enabled` | Enable two-stage (coarse + fine) optimization |
| `period_range` | `{start, stop, step}` for RSI period grid |
| `lower_range` | `{start, stop, step}` for RSI lower bound grid |
| `upper_range` | `{start, stop, step}` for RSI upper bound grid |

### Walk-Forward

| Parameter | Default | Description |
|-----------|---------|-------------|
| `enabled` | `true`/`false` | Enable walk-forward validation |
| `is_months` | 4–6 | In-sample window months |
| `oos_months` | 2 | Out-of-sample window months |
| `step_months` | 2 | Step size between windows |
| `min_windows` | 3 | Minimum required windows |

### Data Filtering

| Parameter | Default | Description |
|-----------|---------|-------------|
| `min_volume` | 200K–1M | Minimum daily volume |
| `max_volume` | varies | Maximum daily volume |
| `min_price` | 5–15 | Minimum stock price |
| `max_price` | 200–350 | Maximum stock price |
| `min_market_cap` | 100M–500M | Minimum market cap |
| `max_market_cap` | varies | Maximum market cap |

### Storage

| Parameter | Default | Description |
|-----------|---------|-------------|
| `storage_backend` | `"postgres"` | Storage backend (only `"postgres"` is supported) |

---

## Data Persistence (Storage Backend)

The app persists all state (backtest results, positions, orders, session
metadata) to Postgres. The backend is selected in `config/{env}.json`:

```json
"storage_backend": "postgres"  // Postgres database
```

All persistence goes through the `StorageBackend` ABC (`storage/backend.py`).
A shared singleton (`storage/__init__.py`) selects the configured backend at
startup.

### Postgres (`storage/postgres.py`)

Set `DATABASE_URL`. Tables auto-create on first use:

| Table | Key Columns |
|-------|-------------|
| `backtest_results` | `run_timestamp`, `environment`, BacktestResult fields incl. `strategy_name` + `params` |
| `position_snapshots` | `snapshot_timestamp`, `environment`, Position fields incl. `strategy_name` + `intraday` |
| `session_metadata` | `timestamp`, `environment`, `metadata` (JSONB) |

All tables have an `environment` column — dev/qa/prod data stays isolated.

### Spinning up Postgres locally (macOS)

Install and start a local Postgres, then point
the app at it with `DATABASE_URL` + `"storage_backend": "postgres"`. Tables
auto-create on first connect, so no migrations are needed.

```bash
# 1. Install (Homebrew)
brew install postgresql@16

# 2. Start it — either as a one-off (stops when you stop it)…
/opt/homebrew/opt/postgresql@16/bin/pg_ctl \
  -D /opt/homebrew/var/postgresql@16 -l /tmp/postgres.log start

#    …or as a background service (survives reboots):
brew services start postgresql@16

# 3. Create a role + database (password prompted)
/opt/homebrew/opt/postgresql@16/bin/psql -h localhost -d postgres \
  -c "CREATE ROLE trading_user LOGIN PASSWORD 'trading_pass';" \
  -c "CREATE DATABASE trading_algo_dryrun OWNER trading_user;"

# 4. Run the app pointing at local Postgres. Load .env for Alpaca keys first,
#    then override DATABASE_URL (and KEEP_ALIVE=false so the process exits after
#    one cycle instead of sleeping until SCHEDULE_TIME):
export DATABASE_URL='postgresql://trading_user:trading_pass@localhost:5432/trading_algo_dryrun'
export KEEP_ALIVE=false
python app/main.py --test-mode --dry-run --force-backtest
```

> `storage_backend` in `config/dev.json` must be `"postgres"` for the above to
> persist anything. If `DATABASE_URL` is unset,
> persistence silently no-ops (`PostgresStorage` logs `DATABASE_URL not set`).

> **Skip walk-forward for quick local runs.** With `"walk_forward": {"enabled": true}`
> the cycle runs multi-hour validation over the full universe before reaching the
> trading/persistence phase. Set `"walk_forward": {"enabled": false}` in
> `config/{env}.json` (and restore it afterward) — there is no CLI/env override.

To verify a run wrote rows:

```bash
/opt/homebrew/opt/postgresql@16/bin/psql -h localhost -U trading_user -d trading_algo_dryrun \
  -c "SELECT count(*) FROM backtest_results;" \
  -c "SELECT count(*) FROM position_snapshots;" \
  -c "SELECT count(*) FROM orders;"
```

Stop the one-off server when done:

```bash
/opt/homebrew/opt/postgresql@16/bin/pg_ctl -D /opt/homebrew/var/postgresql@16 stop
```

### Backtest Results Schema

| Column | Used In Trading? |
|--------|:---:|
| `symbol` | ✅ Fetch live RSI/price, place orders |
| `rsi_period`, `rsi_lower`, `rsi_upper` | ✅ Live RSI recalculation & entry checks |
| `strategy_name` | ✅ Route results/positions to the owning strategy |
| `params` | ✅ Exact strategy parameters used (JSONB / JSON string) |
| `total_return` | ✅ `TradingOpportunity.backtest_return` |
| `alpha` | ✅ Sort/filter opportunities |
| `num_trades`, `win_rate` | ✅ Filter low-sample / low-win opportunities |
| `buy_and_hold_return`, `avg_trade_duration`, `max_drawdown`, `sharpe_ratio` | Reference / analytics only |
| `calmar_ratio`, `composite_score` | Composite ranking |
| `profitable`, `current_rsi` | Applied during filtering, not runtime |

---

## Algorithm Workflow

1. **Position Check** — Reconcile cloud/broker positions, update prices
2. **Exit Signals** — Check existing positions for exit conditions (intraday positions are managed by the bar loop, not the daily OCO refresh)
3. **Universe Selection** — Filter stocks by price, volume, market cap
4. **Backtesting** — For each enabled strategy: grid-optimize across the universe (optionally with walk-forward validation); merge + filter results
5. **Entry Signals** — Identify long & short opportunities per strategy (session strategies in the daily cycle; bar-loop strategies via the bar engine during RTH)
6. **Position Sizing** — Calculate shares based on risk parameters, per-strategy allocation budgets & leverage caps
7. **Order Execution** — Place bracket/OCO orders (entry + stop-loss + take-profit); bar-loop positions close at session end
8. **Data Persistence** — Save results, positions, and metadata to the active storage backend
9. **(Keep-alive only)** — Bar-loop worker evaluates intraday strategies every 60s during RTH and force-closes intraday positions after the 16:00 ET close

## Deployment

### GCP Cloud Run

**Do not** set `KEEP_ALIVE`. The container exits after each cycle, allowing scale-to-zero.

### Coolify

Set `KEEP_ALIVE=true` to keep the container running after the cycle for SSH access.

| Platform | `KEEP_ALIVE` | Behavior |
|----------|:---:|---|
| GCP Cloud Run | unset / `false` | Exit → scale to zero |
| Coolify | `true` | Idle indefinitely → SSH stays open |

### Health Check

The health server listens on port **8080** by default. Override with `HEALTH_PORT` if needed.

---

## Todo

- [x] Place OCO order types at day start for existing positions
- [x] Improve portfolio allocation methodology (per-strategy allocation weights)
- [ ] Clean up trading engine (limits/stops calculated multiple times)
- [ ] Check that NYSE volumes are not doubled
- [ ] Pass 10% of equity to backtester for more accurate position sizing
- [ ] Improve optimization strategies (look at win rate, not just ROI)
- [ ] Add better position reconciliation for manual orders
- [ ] Add daily per-strategy performance tracking + dashboard (see §4.10 of `MULTI_STRATEGY_PLAN.md`)
- [ ] Implement the RVOL-ORB intraday strategy (see `MULTI_STRATEGY_PLAN.md` Phase E)
