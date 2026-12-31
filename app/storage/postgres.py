"""
Postgres storage backend implementing the StorageBackend ABC.

Uses asyncpg with a synchronous bridge (asyncio.run) so callers don't need
to change.  Schema is auto-created on first use (DDL is idempotent).

Requires DATABASE_URL env var when STORAGE_BACKEND=postgres.
"""
import asyncio
import json
import logging
import math
import threading
import time
from datetime import date, datetime, timezone
from decimal import Decimal
from typing import TYPE_CHECKING, Any, Dict, List, Optional, cast

import asyncpg
import pandas as pd

from storage.backend import (
    StorageBackend,
    backtest_result_to_dict,
    clean_record_for_save,
    dict_to_backtest_result,
    normalize_position_for_save,
    normalize_strategy_performance_record,
    order_to_dict,
    dict_to_order,
    retention_cutoff_timestamp,
    POSITION_FIELDS,
    POSITION_METADATA_FIELDS,
    CLOSED_TRADE_FIELDS,
    closed_trade_key,
    _coerce_na_to_none,
    _safe_datetime,
    _safe_str,
    ORDER_FIELDS,
    STRATEGY_EVALUATION_FIELDS,
    STRATEGY_PERFORMANCE_FIELDS,
)

if TYPE_CHECKING:
    from config import Config
    from strategies.base import BacktestResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Synchronous bridge helpers
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Persistent event loop
# ---------------------------------------------------------------------------


class _DBLoop:
    """Holds the single long-lived event loop (and its thread) for asyncpg."""

    loop: Optional[asyncio.AbstractEventLoop] = None
    thread: Optional[threading.Thread] = None
    lock = threading.Lock()


def _get_db_loop() -> asyncio.AbstractEventLoop:
    """Return a single long-lived event loop, starting it on demand.

    asyncpg pools are bound to the event loop that created them.  Running every
    database call on one persistent loop (instead of a throwaway loop per call)
    keeps the pool valid for the whole process and eliminates the
    ``Event loop is closed`` failures that occur when per-call loops are
    garbage-collected while their pool connections are still alive.
    """
    with _DBLoop.lock:
        if _DBLoop.loop is None or _DBLoop.loop.is_closed():
            _DBLoop.loop = asyncio.new_event_loop()
            _DBLoop.thread = threading.Thread(
                target=_DBLoop.loop.run_forever,
                name="asyncpg-loop",
                daemon=True,
            )
            _DBLoop.thread.start()
        return _DBLoop.loop


def _sync(coro):
    """Run a coroutine to completion on the persistent database loop.

    All asyncpg calls are funnelled through a single long-lived loop so the
    loop-bound pool stays valid for the lifetime of the process.  Safe to call
    from any thread — the main trading loop and the Waitress health-server
    daemon thread alike.
    """
    loop = _get_db_loop()
    return asyncio.run_coroutine_threadsafe(coro, loop).result()


def _pool_is_closed(pool) -> bool:
    """True only if ``pool`` is a real asyncpg pool reporting closed.

    Mock pools used in tests report a truthy ``is_closed()`` value, so we
    only treat an actual ``True`` as closed.
    """
    if pool is None:
        return True
    try:
        result = pool.is_closed()
    except (AttributeError, TypeError):
        return False
    return result is True


def _json_default(value):
    """JSON encoder fallback: convert non-serializable values to primitives."""
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (bytes, bytearray)):
        return str(value)
    if hasattr(value, "isoformat"):  # pd.Timestamp and other date-likes
        return value.isoformat()
    return str(value)


def _deserialize_metadata(raw: Any) -> Dict[str, Any]:
    """Decode the ``session_metadata.metadata`` JSONB column safely.

    asyncpg returns ``jsonb`` as text (no codec is registered on this pool),
    so parse it here; tolerate a dict (if a codec is ever added), bytes, empty
    strings, and malformed payloads without raising.
    """
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8", "replace")
    if isinstance(raw, str):
        if not raw.strip():
            return {}
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


# ---------------------------------------------------------------------------
# DDL (idempotent CREATE IF NOT EXISTS)
# ---------------------------------------------------------------------------

_DDL_BACKTEST_RESULTS = """
CREATE TABLE IF NOT EXISTS backtest_results (
    id              SERIAL PRIMARY KEY,
    run_timestamp   TEXT        NOT NULL,
    environment     TEXT        NOT NULL,
    symbol          TEXT        NOT NULL,
    rsi_period      INTEGER     NOT NULL,
    rsi_lower       INTEGER     NOT NULL,
    rsi_upper       INTEGER     NOT NULL,
    total_return        DOUBLE PRECISION,
    buy_and_hold_return DOUBLE PRECISION,
    alpha               DOUBLE PRECISION,
    num_trades          INTEGER,
    win_rate            DOUBLE PRECISION,
    avg_trade_duration  DOUBLE PRECISION,
    max_drawdown        DOUBLE PRECISION,
    sharpe_ratio        DOUBLE PRECISION,
    calmar_ratio        DOUBLE PRECISION DEFAULT 0.0,
    composite_score     DOUBLE PRECISION DEFAULT 0.0,
    direction           TEXT            DEFAULT 'long',
    profitable          BOOLEAN,
    current_rsi         DOUBLE PRECISION,
    strategy_name       TEXT            DEFAULT 'rsi_mean_reversion',
    params              JSONB,
    created_at          TIMESTAMPTZ     DEFAULT NOW()
);
-- Idempotent migration for pre-existing tables (ADD COLUMN IF NOT EXISTS).
ALTER TABLE backtest_results
    ADD COLUMN IF NOT EXISTS strategy_name TEXT DEFAULT 'rsi_mean_reversion';
ALTER TABLE backtest_results
    ADD COLUMN IF NOT EXISTS params JSONB;
CREATE INDEX IF NOT EXISTS idx_bt_timestamp
    ON backtest_results (run_timestamp, environment);
"""

_DDL_POSITION_SNAPSHOTS = """
CREATE TABLE IF NOT EXISTS position_snapshots (
    id                  SERIAL PRIMARY KEY,
    snapshot_timestamp  TEXT        NOT NULL,
    environment         TEXT        NOT NULL,
    symbol              TEXT        NOT NULL,
    shares              DOUBLE PRECISION,
    entry_price         DOUBLE PRECISION,
    current_price       DOUBLE PRECISION,
    current_rsi         DOUBLE PRECISION,
    entry_date          TIMESTAMPTZ,
    rsi_period          INTEGER,
    rsi_lower           INTEGER,
    rsi_upper           INTEGER,
    alpha               DOUBLE PRECISION,
    stop_loss_price     DOUBLE PRECISION,
    take_profit_price   DOUBLE PRECISION,
    closed              BOOLEAN     DEFAULT FALSE,
    exit_date           TIMESTAMPTZ,
    exit_price          DOUBLE PRECISION,
    realized_return     DOUBLE PRECISION,
    exit_reason         TEXT,
    side                TEXT        DEFAULT 'long',
    order_id            TEXT,
    client_order_id     TEXT,
    strategy_name       TEXT        DEFAULT 'rsi_mean_reversion',
    intraday            BOOLEAN     DEFAULT FALSE,
    created_at          TIMESTAMPTZ DEFAULT NOW()
);
-- Idempotent migration for pre-existing tables (ADD COLUMN IF NOT EXISTS).
ALTER TABLE position_snapshots
    ADD COLUMN IF NOT EXISTS strategy_name TEXT DEFAULT 'rsi_mean_reversion';
ALTER TABLE position_snapshots
    ADD COLUMN IF NOT EXISTS intraday BOOLEAN DEFAULT FALSE;
ALTER TABLE position_snapshots
    ADD COLUMN IF NOT EXISTS exit_reason TEXT;
CREATE INDEX IF NOT EXISTS idx_ps_timestamp
    ON position_snapshots (snapshot_timestamp, environment);
"""

_DDL_SESSION_METADATA = """
CREATE TABLE IF NOT EXISTS session_metadata (
    id          SERIAL PRIMARY KEY,
    timestamp   TEXT        NOT NULL,
    environment TEXT        NOT NULL,
    metadata    JSONB       NOT NULL,
    created_at  TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_sm_timestamp
    ON session_metadata (timestamp, environment);
"""

_DDL_ORDERS = """
CREATE TABLE IF NOT EXISTS orders (
    id              SERIAL PRIMARY KEY,
    environment     TEXT        NOT NULL,
    client_order_id TEXT        NOT NULL,
    order_id        TEXT,
    symbol          TEXT        NOT NULL,
    side            TEXT,
    qty             DOUBLE PRECISION,
    order_type      TEXT,
    order_class     TEXT,
    status          TEXT,
    stop_price      DOUBLE PRECISION,
    limit_price     DOUBLE PRECISION,
    submitted_at    TIMESTAMPTZ,
    filled_at       TIMESTAMPTZ,
    leg             TEXT,
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    CONSTRAINT uq_orders_env_client UNIQUE (environment, client_order_id)
);
CREATE INDEX IF NOT EXISTS idx_orders_env_symbol
    ON orders (environment, symbol);
"""

_DDL_STRATEGY_PERFORMANCE = """
CREATE TABLE IF NOT EXISTS strategy_daily_performance (
    id                  SERIAL PRIMARY KEY,
    snapshot_date       TEXT        NOT NULL,
    environment         TEXT        NOT NULL,
    strategy_name       TEXT        NOT NULL,
    equity              DOUBLE PRECISION,
    allocation_weight   DOUBLE PRECISION,
    budget_notional     DOUBLE PRECISION,
    open_positions      INTEGER     DEFAULT 0,
    open_market_value   DOUBLE PRECISION,
    unrealized_pnl      DOUBLE PRECISION,
    realized_pnl        DOUBLE PRECISION,
    created_at          TIMESTAMPTZ DEFAULT NOW(),
    CONSTRAINT uq_sdp_env_date_strategy
        UNIQUE (environment, snapshot_date, strategy_name)
);
CREATE INDEX IF NOT EXISTS idx_sdp_date
    ON strategy_daily_performance (environment, snapshot_date);
"""

_DDL_STRATEGY_EVALUATIONS = """
CREATE TABLE IF NOT EXISTS strategy_evaluations (
    id                    SERIAL PRIMARY KEY,
    environment           TEXT        NOT NULL,
    iso_week              TEXT        NOT NULL,
    data_before           TEXT        NOT NULL,
    strategy_name         TEXT        NOT NULL,
    mode                  TEXT        NOT NULL,
    status                TEXT        NOT NULL,
    reason                TEXT,
    n_trades              INTEGER     DEFAULT 0,
    n_excluded            INTEGER     DEFAULT 0,
    win_rate              DOUBLE PRECISION,
    expected_win_rate     DOUBLE PRECISION,
    mean_return           DOUBLE PRECISION,
    expected_mean_return  DOUBLE PRECISION,
    shrunk_return         DOUBLE PRECISION,
    evidence              DOUBLE PRECISION,
    multiplier            DOUBLE PRECISION NOT NULL,
    base_weight           DOUBLE PRECISION NOT NULL,
    recommended_weight    DOUBLE PRECISION NOT NULL,
    applied_weight        DOUBLE PRECISION NOT NULL,
    details               JSONB,
    created_at            TIMESTAMPTZ DEFAULT NOW(),
    CONSTRAINT uq_strategy_evaluations
        UNIQUE (environment, iso_week, strategy_name)
);
"""

_DDL_PENDING_SIGNALS = """
CREATE TABLE IF NOT EXISTS pending_signals (
    id              SERIAL PRIMARY KEY,
    environment     TEXT        NOT NULL,
    symbol          TEXT        NOT NULL,
    direction       TEXT        NOT NULL DEFAULT 'long',
    strategy_name   TEXT        DEFAULT 'rsi_mean_reversion',
    opportunity     JSONB       NOT NULL,
    status          TEXT        NOT NULL DEFAULT 'queued',
    reason          TEXT,
    queued_at       TIMESTAMPTZ DEFAULT NOW(),
    resolved_at     TIMESTAMPTZ,
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    CONSTRAINT uq_pending_env_symbol_dir UNIQUE (environment, symbol, direction)
);
CREATE INDEX IF NOT EXISTS idx_pending_env_status
    ON pending_signals (environment, status);
"""

_DDL_UNSETTLED_ENTRIES = """
CREATE TABLE IF NOT EXISTS unsettled_entries (
    id                SERIAL PRIMARY KEY,
    environment       TEXT        NOT NULL,
    client_order_id   TEXT        NOT NULL,
    order_id          TEXT,
    symbol            TEXT        NOT NULL,
    entry             JSONB       NOT NULL,
    first_seen        TIMESTAMPTZ DEFAULT NOW(),
    CONSTRAINT uq_unsettled_env_coid UNIQUE (environment, client_order_id)
);
"""

_DDL_POSITION_METADATA = """
CREATE TABLE IF NOT EXISTS position_metadata (
    id                    SERIAL PRIMARY KEY,
    environment           TEXT        NOT NULL,
    symbol                TEXT        NOT NULL,
    strategy_name         TEXT        NOT NULL DEFAULT 'unattributed',
    rsi_period            INTEGER,
    rsi_lower             INTEGER,
    rsi_upper             INTEGER,
    alpha                 DOUBLE PRECISION,
    composite_score       DOUBLE PRECISION,
    stop_loss_price       DOUBLE PRECISION,
    take_profit_price     DOUBLE PRECISION,
    intraday              BOOLEAN     DEFAULT FALSE,
    entry_client_order_id TEXT,
    entry_order_id        TEXT,
    entry_date            TIMESTAMPTZ,
    current_rsi           DOUBLE PRECISION,
    side                  TEXT        DEFAULT 'long',
    quantity              DOUBLE PRECISION,
    entry_price           DOUBLE PRECISION,
    created_at            TIMESTAMPTZ DEFAULT NOW(),
    updated_at            TIMESTAMPTZ DEFAULT NOW(),
    CONSTRAINT uq_position_metadata_env_symbol UNIQUE (environment, symbol)
);
"""

_DDL_CLOSED_TRADES = """
CREATE TABLE IF NOT EXISTS closed_trades (
    id                    SERIAL PRIMARY KEY,
    environment           TEXT        NOT NULL,
    symbol                TEXT        NOT NULL,
    side                  TEXT        DEFAULT 'long',
    quantity              DOUBLE PRECISION,
    entry_price           DOUBLE PRECISION,
    exit_price            DOUBLE PRECISION,
    entry_date            TIMESTAMPTZ,
    exit_date             TIMESTAMPTZ,
    realized_return       DOUBLE PRECISION,
    exit_reason           TEXT,
    exit_price_estimated  BOOLEAN     DEFAULT FALSE,
    strategy_name         TEXT,
    entry_client_order_id TEXT,
    exit_order_id         TEXT,
    dedup_key             TEXT        NOT NULL,
    created_at            TIMESTAMPTZ DEFAULT NOW(),
    CONSTRAINT uq_closed_trades_env_key UNIQUE (environment, dedup_key)
);
CREATE INDEX IF NOT EXISTS idx_closed_trades_exit
    ON closed_trades (environment, exit_date);
"""

# One-time, idempotent migration from the legacy snapshot model.  Each
# statement only runs while its target table has no rows for the environment,
# and seeds from the LATEST snapshot only (OPEN rows -> position_metadata,
# CLOSED rows -> closed_trades).  NULL exit prices are preserved and flagged
# exit_price_estimated.  The key expression must stay in sync with
# storage.backend.closed_trade_key.
_KEY_SQL = (
    "COALESCE(NULLIF(NULLIF(lower(client_order_id), 'nan'), 'none'), '') <> ''"
)
_MIGRATE_METADATA_SQL = """
INSERT INTO position_metadata
    (environment, symbol, strategy_name, rsi_period, rsi_lower, rsi_upper,
     alpha, stop_loss_price, take_profit_price, intraday,
     entry_client_order_id, entry_order_id, entry_date, current_rsi,
     side, quantity, entry_price)
SELECT DISTINCT ON (symbol)
    environment, symbol, COALESCE(strategy_name, 'rsi_mean_reversion'),
    rsi_period, rsi_lower, rsi_upper, alpha, stop_loss_price,
    take_profit_price, COALESCE(intraday, FALSE),
    CASE WHEN """ + _KEY_SQL + """ THEN client_order_id END,
    order_id, entry_date, current_rsi,
    COALESCE(side, CASE WHEN shares < 0 THEN 'short' ELSE 'long' END),
    shares, entry_price
FROM position_snapshots
WHERE environment = $1
  AND snapshot_timestamp = (SELECT MAX(snapshot_timestamp)
                            FROM position_snapshots WHERE environment = $1)
  AND COALESCE(closed, FALSE) = FALSE
  AND NOT EXISTS (SELECT 1 FROM position_metadata WHERE environment = $1)
ORDER BY symbol, id DESC
ON CONFLICT (environment, symbol) DO NOTHING
"""
_MIGRATE_CLOSED_SQL = """
INSERT INTO closed_trades
    (environment, symbol, side, quantity, entry_price, exit_price, entry_date,
     exit_date, realized_return, exit_reason, exit_price_estimated,
     strategy_name, entry_client_order_id, dedup_key)
SELECT DISTINCT ON (dk)
    environment, symbol, side, shares, entry_price, exit_price, entry_date,
    exit_date, realized_return, exit_reason, (exit_price IS NULL),
    COALESCE(strategy_name, 'rsi_mean_reversion'), cid, dk
FROM (
    SELECT environment, symbol, shares, entry_price, exit_price, entry_date,
           exit_date, realized_return, exit_reason, strategy_name, id,
           COALESCE(side, CASE WHEN shares < 0 THEN 'short' ELSE 'long' END)
               AS side,
           CASE WHEN """ + _KEY_SQL + """ THEN client_order_id END AS cid,
           CASE WHEN """ + _KEY_SQL + """ THEN client_order_id
                ELSE symbol || '|' || COALESCE(side,
                         CASE WHEN shares < 0 THEN 'short' ELSE 'long' END)
                     || '|' || COALESCE(to_char(entry_date AT TIME ZONE 'UTC',
                                        'YYYY-MM-DD"T"HH24:MI:SS'), '')
           END AS dk
    FROM position_snapshots
    WHERE environment = $1
      AND snapshot_timestamp = (SELECT MAX(snapshot_timestamp)
                                FROM position_snapshots WHERE environment = $1)
      AND closed IS TRUE
      AND NOT EXISTS (SELECT 1 FROM closed_trades WHERE environment = $1)
) s
ORDER BY dk, id DESC
ON CONFLICT (environment, dedup_key) DO NOTHING
"""

_ALL_DDL = (
    _DDL_BACKTEST_RESULTS + _DDL_POSITION_SNAPSHOTS
    + _DDL_SESSION_METADATA + _DDL_ORDERS
    + _DDL_STRATEGY_PERFORMANCE + _DDL_STRATEGY_EVALUATIONS
    + _DDL_PENDING_SIGNALS
    + _DDL_UNSETTLED_ENTRIES + _DDL_POSITION_METADATA + _DDL_CLOSED_TRADES
)

# ---------------------------------------------------------------------------
# Column-name helpers
# ---------------------------------------------------------------------------

_BACKTEST_COLS = [
    "symbol", "rsi_period", "rsi_lower", "rsi_upper",
    "total_return", "buy_and_hold_return", "alpha",
    "num_trades", "win_rate", "avg_trade_duration",
    "max_drawdown", "sharpe_ratio", "calmar_ratio",
    "composite_score", "direction", "profitable", "current_rsi",
    "strategy_name", "params",
]

# Position columns are the single source of truth from backend.py so the
# Postgres schema cannot drift from the shared serialization schema (previous
# drift here silently dropped order_id/client_order_id).
_POSITION_COLS = POSITION_FIELDS

# Column types for position_metadata / closed_trades / strategy_evaluations
# writes.  asyncpg is strict
# about parameter types: Alpaca order ids arrive as ``uuid.UUID`` (rejected for
# TEXT: "expected str, got UUID"), strategy params as numpy ints, and so on.
# Every value is coerced to its column's native Python type before binding.
_INT_COLS = frozenset({
    "rsi_period", "rsi_lower", "rsi_upper", "n_trades", "n_excluded"})
_FLOAT_COLS = frozenset({
    "alpha", "composite_score", "stop_loss_price", "take_profit_price",
    "current_rsi", "quantity", "entry_price", "exit_price",
    "realized_return", "win_rate", "expected_win_rate", "mean_return",
    "expected_mean_return", "shrunk_return", "evidence", "multiplier",
    "base_weight", "recommended_weight", "applied_weight"})
_BOOL_COLS = frozenset({"intraday", "exit_price_estimated"})
_DATETIME_COLS = frozenset({"entry_date", "exit_date"})


def _coerce_param(col: str, value: Any) -> Any:
    """``value`` as the Python type asyncpg expects for column ``col``
    (TEXT for anything not listed above); missing values become None."""
    if col in _DATETIME_COLS:
        return _safe_datetime(value)
    if col in _BOOL_COLS:
        return bool(_coerce_na_to_none(value))
    value = _coerce_na_to_none(value)
    if value is None:
        return None
    if col in _INT_COLS:
        return int(value)
    if col in _FLOAT_COLS:
        out = float(value)
        return out if math.isfinite(out) else None
    return _safe_str(value)

# ---------------------------------------------------------------------------
# PostgresStorage
# ---------------------------------------------------------------------------


class PostgresStorage(StorageBackend):
    """Storage backend backed by a Postgres database via asyncpg."""

    # asyncpg pools are bound to the event loop that created them and cannot
    # be used from other threads/loops (raises "Event loop is closed").  All
    # database I/O is therefore funnelled through a single persistent loop
    # (see _sync/_get_db_loop) so one pool stays valid process-wide.

    def __init__(self, database_url: Optional[str] = None):
        # type: ignore # pylint: disable=import-outside-toplevel
        from config import globalConfig

        self._dsn = database_url or getattr(globalConfig, "DATABASE_URL", "")
        self._env = globalConfig.ENVIRONMENT
        self._connected = False
        self._pool = None
        self._last_connect_attempt = 0.0
        self._connect_lock = threading.Lock()

        if not self._dsn:
            logger.error(
                "DATABASE_URL not set — PostgresStorage will be unavailable. "
                "Set the DATABASE_URL env var."
            )
            return

        self._try_connect()

    # Seconds between reconnect attempts while the database is unreachable.
    _RECONNECT_INTERVAL = 30.0

    def _try_connect(self) -> bool:
        """Create the pool and ensure the schema; return True on success."""
        self._last_connect_attempt = time.monotonic()
        try:
            _sync(self._init_pool_and_schema())
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error(
                "Failed to initialise Postgres pool / schema: %s", exc)
            self._connected = False
        return self._connected

    def _ensure_connected(self) -> bool:
        """Return True if connected, retrying the connection when it is not.

        A failed connect at startup (e.g. the app container came up before
        the database after a host reboot) used to leave the backend
        disconnected for the life of the process, so nothing was saved and
        the dashboard showed no positions or history.  Retries are throttled
        to one every ``_RECONNECT_INTERVAL`` seconds.  Call only from sync
        code, never from a coroutine on the DB loop.
        """
        if self._connected:
            return True
        if not self._dsn:
            return False
        with self._connect_lock:
            if self._connected:
                return True
            if (time.monotonic() - self._last_connect_attempt
                    < self._RECONNECT_INTERVAL):
                return False
            logger.info("Postgres not connected — retrying connection")
            return self._try_connect()

    # -- pool & schema -------------------------------------------------------

    async def _init_pool_and_schema(self) -> None:
        pool = await self._get_pool()
        if pool is None:
            raise RuntimeError("Could not create Postgres pool")
        async with pool.acquire() as conn:
            await conn.execute(_ALL_DDL)
            await self._migrate_positions_model(conn)
        self._connected = True
        logger.info(
            "Postgres pool connected & schema ensured (env=%s)", self._env)

    async def _migrate_positions_model(self, conn) -> None:
        """Seed position_metadata / closed_trades from the latest snapshot.

        Idempotent (each seed is a no-op once its table has rows for this
        environment) and best-effort: a failure is logged and never blocks
        startup, since reconcile adopts any unseeded broker position anyway.
        """
        try:
            for sql in (_MIGRATE_METADATA_SQL, _MIGRATE_CLOSED_SQL):
                status = await conn.execute(sql, self._env)
                logger.info("Positions-model migration (%s): %s",
                            sql.split()[2], status)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error("Positions-model migration failed: %s", exc)

    async def _get_pool(self) -> Optional[asyncpg.Pool]:
        """Return the shared pool, (re)creating it on the persistent loop.

        Because every call runs on the one persistent loop, a single pool
        suffices.  Closed pools (e.g. after a database restart) are recreated
        transparently.
        """
        if self._pool is not None and not _pool_is_closed(self._pool):
            return self._pool

        try:
            self._pool = await asyncpg.create_pool(
                self._dsn, min_size=1, max_size=4, command_timeout=30)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error("Failed to create Postgres pool: %s", exc)
            return None
        return self._pool

    async def _fetch(self, query: str, *args) -> List[asyncpg.Record]:
        if not self._connected:
            return []
        pool = await self._get_pool()
        if pool is None:
            return []
        async with pool.acquire() as conn:
            return await conn.fetch(query, *args)

    async def _execute(self, query: str, *args) -> str:
        if not self._connected:
            return "NOT_CONNECTED"
        pool = await self._get_pool()
        if pool is None:
            return "NOT_CONNECTED"
        async with pool.acquire() as conn:
            return await conn.execute(query, *args)

    # -- dashboard DB browsing (read-only) -----------------------------------

    def is_available(self) -> bool:
        """Connected to Postgres (retrying the connection if it is not)."""
        return self._ensure_connected()

    def db_browse_enabled(self) -> bool:
        """Postgres supports the dashboard "Database" tab."""
        return self._ensure_connected()

    def db_list_tables(self) -> List[str]:
        """List browsable application tables (public schema, base tables only)."""
        if not self._ensure_connected():
            return []
        sql = """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'public'
              AND table_type = 'BASE TABLE'
            ORDER BY table_name
        """
        try:
            rows = _sync(self._fetch(sql))
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error("db_list_tables failed: %s", exc)
            return []
        return [str(r["table_name"]) for r in rows]

    def db_fetch_table(
        self, table: str, limit: int = 100, offset: int = 0
    ) -> Dict[str, Any]:
        """Fetch a page of rows from ``table`` (read-only, allowlist-validated).

        The table name is validated against ``db_list_tables()`` before being
        interpolated into SQL, so it can never be a raw injection vector.
        """
        if not self._ensure_connected():
            raise ValueError("Database not connected")

        tables = self.db_list_tables()
        if table not in tables:
            raise ValueError(
                f"Unknown table '{table}'. Available: {tables or 'none'}")

        # Interpolating after allowlist validation is safe (identifier only).
        count_sql = f'SELECT COUNT(*) AS n FROM "{table}"'
        rows_sql = (
            f'SELECT * FROM "{table}" '
            "ORDER BY 1 LIMIT $1 OFFSET $2"
        )
        # Column names come from the catalog, NOT from the returned rows: an
        # empty page (or a table with no rows at all) would otherwise report
        # zero columns, and the dashboard would render a header-less grid.
        cols_sql = (
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = 'public' AND table_name = $1 "
            "ORDER BY ordinal_position"
        )

        try:
            count_rows = _sync(self._fetch(count_sql))
            total = int(count_rows[0]["n"]) if count_rows else 0
            records = _sync(self._fetch(rows_sql, limit, offset))
            col_rows = _sync(self._fetch(cols_sql, table))
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error("db_fetch_table(%s) failed: %s", table, exc)
            raise

        rows = [dict(r) for r in records]
        columns = [str(r["column_name"]) for r in col_rows]

        # JSON-safe value conversion (asyncpg types → primitives).
        # Non-finite floats (NaN/Infinity) would be emitted by Flask's jsonify
        # as invalid JSON, so normalize them to None before returning.
        import decimal  # pylint: disable=import-outside-toplevel
        for row in rows:
            for key, value in list(row.items()):
                if value is None:
                    continue
                if isinstance(value, float) and not math.isfinite(value):
                    row[key] = None
                elif isinstance(value, datetime):
                    row[key] = value.isoformat()
                elif isinstance(value, (decimal.Decimal,)):
                    converted = float(value)
                    row[key] = converted if math.isfinite(converted) else None
                elif isinstance(value, (bytes, bytearray)):
                    row[key] = str(value)
                elif hasattr(value, "isoformat"):  # dates, etc.
                    row[key] = value.isoformat()

        return {
            "table": table,
            "columns": columns,
            "rows": rows,
            "total": total,
            "limit": limit,
            "offset": offset,
        }

    # -- save_backtest_results -----------------------------------------------

    def save_backtest_results(
        self, results: "List[BacktestResult]", timestamp: Optional[str] = None
    ) -> bool:
        if not self._ensure_connected():
            logger.error(
                "Postgres not connected — cannot save backtest results")
            return False

        if timestamp is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        rows: List[tuple] = []
        for r in results:
            d = backtest_result_to_dict(r)
            rows.append((
                timestamp, self._env,
                d["symbol"],
                d["rsi_period"], d["rsi_lower"], d["rsi_upper"],
                d["total_return"], d["buy_and_hold_return"],
                d["alpha"], d["num_trades"], d["win_rate"],
                d["avg_trade_duration"], d["max_drawdown"],
                d["sharpe_ratio"], d["calmar_ratio"],
                d["composite_score"], d["direction"], d["profitable"],
                d["current_rsi"], str(d["strategy_name"]), d.get("params"),
            ))

        col_placeholders = ", ".join(
            f"${i}" for i in range(1, len(_BACKTEST_COLS) + 3)
        )
        sql = (
            "INSERT INTO backtest_results "
            "(run_timestamp, environment, " + ", ".join(_BACKTEST_COLS) + ") "
            "VALUES (" + col_placeholders + ")"
        )

        try:
            _sync(self._execute_many(sql, rows))
            logger.info(
                "Saved %d backtest results to Postgres (run=%s)", len(
                    results), timestamp
            )
            return True
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error("Error saving backtest results to Postgres: %s", exc)
            return False

    async def _execute_many(self, sql: str, rows: List[tuple]) -> None:
        if not self._connected:
            return
        pool = await self._get_pool()
        if pool is None:
            return
        async with pool.acquire() as conn:
            await conn.executemany(sql, rows)

    # -- prune_backtest_results ----------------------------------------------

    def prune_backtest_results(self, retention_days: int) -> int:
        """Delete this environment's backtest results older than the window.

        Scoped to ``self._env`` so one environment's retention can never delete
        another's history. ``run_timestamp`` is a fixed-width
        ``YYYYMMDD_HHMMSS`` string, so the ``<`` comparison is chronological.
        """
        if not self._ensure_connected():
            logger.error(
                "Postgres not connected — cannot prune backtest results")
            return 0

        if not retention_days or retention_days <= 0:
            return 0

        cutoff = retention_cutoff_timestamp(retention_days)
        # A CTE DELETE ... RETURNING lets us count the removed rows in one
        # round-trip (a plain DELETE only reports a "DELETE n" status tag).
        sql = (
            "WITH deleted AS ("
            "  DELETE FROM backtest_results "
            "  WHERE environment = $1 AND run_timestamp < $2 "
            "  RETURNING 1"
            ") SELECT count(*) AS n FROM deleted"
        )
        try:
            rows = _sync(self._fetch(sql, self._env, cutoff))
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error(
                "Error pruning backtest results from Postgres: %s", exc)
            return 0

        deleted = int(rows[0]["n"] or 0) if rows else 0
        if deleted:
            logger.info(
                "Pruned %d backtest results older than %d days (cutoff=%s)",
                deleted, retention_days, cutoff)
        return deleted

    # -- load_backtest_results -----------------------------------------------

    def load_backtest_results(self, filename: str) -> "List[BacktestResult]":
        if not self._ensure_connected():
            logger.error(
                "Postgres not connected — cannot load backtest results")
            return []

        ts = _filename_to_timestamp(filename)
        sql = (
            "SELECT " + ", ".join(_BACKTEST_COLS) + " "
            "FROM backtest_results "
            "WHERE run_timestamp = $1 AND environment = $2"
        )

        try:
            rows = _sync(self._fetch(sql, ts, self._env))
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error(
                "Error loading backtest results from Postgres: %s", exc)
            return []

        if not rows:
            logger.error("No backtest results found for timestamp %s", ts)
            return []

        results: List[BacktestResult] = []
        for row in rows:
            results.append(dict_to_backtest_result(dict(row)))

        logger.info(
            "Loaded %d backtest results from Postgres (run=%s)", len(results), ts)
        return results

    # -- save_positions ------------------------------------------------------

    def save_positions(
        self,
        positions_data,
        _run_number: Optional[int] = None,
        timestamp: Optional[str] = None,
    ) -> bool:
        if not self._ensure_connected():
            logger.error("Postgres not connected — cannot save positions")
            return False

        # Normalise to list-of-dicts (shared serialization logic)
        if isinstance(positions_data, list):
            if not positions_data:
                logger.info("save_positions: empty list — nothing to save")
                return True
            rows_list: List[Dict[str, Any]] = [
                normalize_position_for_save(pos) for pos in positions_data
            ]
        elif isinstance(positions_data, pd.DataFrame):
            rows_list = cast(List[Dict[str, Any]], [
                clean_record_for_save(cast(Dict[str, Any], row))
                for row in positions_data.to_dict(orient="records")
            ])
        else:
            logger.error("Unsupported positions_data type: %s",
                         type(positions_data))
            return False

        if not rows_list:
            logger.info("save_positions: empty rows — nothing to save")
            return True

        if timestamp is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Idempotence: replace any prior rows for this (snapshot_timestamp,
        # environment) so repeated saves within the same second (e.g. an
        # immediate save on open followed by the end-of-session save) do not
        # leave duplicate symbol rows in a single snapshot.
        delete_sql = (
            "DELETE FROM position_snapshots "
            "WHERE snapshot_timestamp = $1 AND environment = $2"
        )

        col_placeholders = ", ".join(
            f"${i}" for i in range(1, len(_POSITION_COLS) + 3)
        )
        sql = (
            "INSERT INTO position_snapshots "
            "(snapshot_timestamp, environment, " + ", ".join(_POSITION_COLS) + ") "
            "VALUES (" + col_placeholders + ")"
        )

        # Numeric columns that represent prices/shares (round to 2 decimal places).
        # Ratio columns (realized_return, alpha) are left at full precision
        # so the frontend can display exact percentages.
        _PRICE_COLS_FOR_ROUND = {
            'shares', 'entry_price', 'current_price', 'exit_price',
            'stop_loss_price', 'take_profit_price',
        }

        tuples: List[tuple] = []
        for d in rows_list:
            tup = (timestamp, self._env)
            for col in _POSITION_COLS:
                val = d.get(col)
                if isinstance(val, float) and col in _PRICE_COLS_FOR_ROUND:
                    val = round(val, 2)
                tup += (val,)
            tuples.append(tup)

        try:
            _sync(self._execute(delete_sql, timestamp, self._env))
            _sync(self._execute_many(sql, tuples))
            logger.info("Saved %d positions to Postgres (snapshot=%s)",
                        len(tuples), timestamp)
            return True
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error("Error saving positions to Postgres: %s", exc)
            return False

    # -- save_strategy_performance --------------------------------------------

    def save_strategy_performance(
        self, records: List[Dict[str, Any]],
        snapshot_date: Optional[str] = None,
    ) -> bool:
        """Upsert one performance row per strategy for a snapshot date.

        Idempotent: re-running the session on the same day replaces the rows
        via ON CONFLICT (environment, snapshot_date, strategy_name).
        """
        if not self._ensure_connected():
            logger.error(
                "Postgres not connected — cannot save strategy performance")
            return False
        if not records:
            return True
        if snapshot_date is None:
            snapshot_date = datetime.now().strftime("%Y-%m-%d")

        cols = STRATEGY_PERFORMANCE_FIELDS
        col_list = ", ".join(cols)
        # ``environment`` is the only column not already present in
        # STRATEGY_PERFORMANCE_FIELDS (which itself starts with snapshot_date),
        # so it is the sole extra column here. Re-listing ``snapshot_date``
        # would make Postgres reject the INSERT with
        # "column \"snapshot_date\" specified more than once".
        placeholders = ", ".join(
            f"${i}" for i in range(2, len(cols) + 2))
        update_set = ", ".join(
            f"{c} = EXCLUDED.{c}"
            for c in cols if c not in ("snapshot_date", "strategy_name"))
        sql = (
            "INSERT INTO strategy_daily_performance "
            "(environment, " + col_list + ") "
            "VALUES ($1, " + placeholders + ") "
            f"ON CONFLICT (environment, snapshot_date, strategy_name) "
            f"DO UPDATE SET {update_set}"
        )

        rows: List[tuple] = []
        for record in records:
            d = normalize_strategy_performance_record(record)
            if snapshot_date:
                d["snapshot_date"] = snapshot_date
            if not d.get("snapshot_date"):
                continue
            tup = (self._env,) + tuple(d.get(c) for c in cols)
            rows.append(tup)
        if not rows:
            return True

        try:
            _sync(self._execute_many(sql, rows))
            logger.info(
                "Saved %d strategy performance rows (date=%s)",
                len(rows), snapshot_date)
            return True
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error(
                "Error saving strategy performance to Postgres: %s", exc)
            return False

    # -- load_strategy_performance ---------------------------------------------

    def load_strategy_performance(
        self, strategy_name: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Load per-strategy daily performance rows (chronological)."""
        if not self._ensure_connected():
            return []

        col_list = ", ".join(STRATEGY_PERFORMANCE_FIELDS)
        query = (
            "SELECT " + col_list + " FROM strategy_daily_performance "
            "WHERE environment = $1"
        )
        args: List[Any] = [self._env]
        if strategy_name is not None:
            args.append(strategy_name)
            query += f" AND strategy_name = ${len(args)}"
        query += " ORDER BY snapshot_date, strategy_name"

        try:
            rows = _sync(self._fetch(query, *args))
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error(
                "Error loading strategy performance from Postgres: %s", exc)
            return []

        return [dict(r) for r in rows]

    # -- strategy_evaluations --------------------------------------------------

    def save_strategy_evaluations(self, rows: List[Dict[str, Any]]) -> bool:
        """Insert one weekly evaluation; an already stored week is kept."""
        if not self._ensure_connected():
            logger.error("Postgres not connected — cannot save evaluation")
            return False
        if not rows:
            return True
        cols = STRATEGY_EVALUATION_FIELDS
        placeholders = ", ".join(f"${i}" for i in range(1, len(cols) + 2))
        sql = (
            "INSERT INTO strategy_evaluations (environment, "
            + ", ".join(cols) + ") VALUES (" + placeholders + ") "
            "ON CONFLICT (environment, iso_week, strategy_name) DO NOTHING"
        )
        try:
            _sync(self._execute_many(sql, [
                (self._env, *(
                    json.dumps(row.get(c), default=_json_default)
                    if c == "details" else _coerce_param(c, row.get(c))
                    for c in cols))
                for row in rows]))
            return True
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error("Error saving strategy evaluation: %s", exc)
            return False

    def load_strategy_evaluations(
        self, weeks: int = 1
    ) -> Optional[List[Dict[str, Any]]]:
        """Rows of the latest ``weeks`` evaluated weeks, newest first."""
        if not self._ensure_connected():
            return None
        try:
            rows = _sync(self._fetch(
                "SELECT " + ", ".join(STRATEGY_EVALUATION_FIELDS)
                + " FROM strategy_evaluations WHERE environment = $1 "
                "AND iso_week IN (SELECT DISTINCT iso_week "
                "FROM strategy_evaluations WHERE environment = $1 "
                "ORDER BY iso_week DESC LIMIT $2) "
                "ORDER BY iso_week DESC, strategy_name",
                self._env, int(weeks)))
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error("Error loading strategy evaluations: %s", exc)
            return None
        return [{**dict(r), "details": _deserialize_metadata(r["details"])}
                for r in rows]

    # -- save_orders ---------------------------------------------------------

    def save_orders(self, orders, timestamp: Optional[str] = None) -> bool:
        """Persist broker orders, upserting by (environment, client_order_id)."""
        if not self._ensure_connected():
            logger.error("Postgres not connected — cannot save orders")
            return False

        if not orders:
            return True

        rows: List[tuple] = []
        for o in orders:
            d = order_to_dict(o)
            rows.append((
                self._env, d["client_order_id"], d["order_id"], d["symbol"],
                d["side"], d["qty"], d["order_type"], d["order_class"],
                d["status"], d["stop_price"], d["limit_price"],
                d["submitted_at"], d["filled_at"], d["leg"],
            ))

        cols = ["environment"] + list(ORDER_FIELDS)
        col_list = ", ".join(cols)
        placeholders = ", ".join(f"${i}" for i in range(1, len(cols) + 1))
        # Upsert all columns except the conflict key (client_order_id).
        update_set = ", ".join(
            f"{c} = EXCLUDED.{c}" for c in ORDER_FIELDS if c != "client_order_id"
        )
        sql = (
            f"INSERT INTO orders ({col_list}) VALUES ({placeholders}) "
            f"ON CONFLICT (environment, client_order_id) DO UPDATE SET {update_set}"
        )

        try:
            _sync(self._execute_many(sql, rows))
            logger.info("Saved %d orders to Postgres", len(orders))
            return True
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error("Error saving orders to Postgres: %s", exc)
            return False

    # -- load_orders ---------------------------------------------------------

    def load_orders(
        self, symbol: Optional[str] = None, status: Optional[str] = None
    ) -> List[Any]:
        """Load orders, optionally filtered by symbol and/or status."""
        if not self._ensure_connected():
            return []

        col_list = ", ".join(ORDER_FIELDS)
        query = f"SELECT {col_list} FROM orders WHERE environment = $1"
        args: List[Any] = [self._env]
        if symbol is not None:
            args.append(symbol)
            query += f" AND symbol = ${len(args)}"
        if status is not None:
            args.append(status.lower())
            query += f" AND status = ${len(args)}"

        try:
            rows = _sync(self._fetch(query, *args))
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error("Error loading orders from Postgres: %s", exc)
            return []

        return [dict_to_order(dict(r)) for r in rows]

    # -- save_metadata -------------------------------------------------------

    def save_metadata(
        self, metadata: dict, timestamp: Optional[str] = None
    ) -> bool:
        if not self._ensure_connected():
            logger.error("Postgres not connected — cannot save metadata")
            return False

        if timestamp is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Round floats in metadata
        clean = _round_dict(metadata)
        clean["timestamp"] = timestamp

        try:
            _sync(self._execute(
                "INSERT INTO session_metadata (timestamp, environment, metadata) "
                "VALUES ($1, $2, $3)",
                timestamp, self._env, json.dumps(clean, default=_json_default),
            ))
            logger.info(
                "Saved session metadata to Postgres (ts=%s)", timestamp)
            return True
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error("Error saving metadata to Postgres: %s", exc)
            return False

    # -- load_session_metadata ------------------------------------------------

    def load_session_metadata(
        self, limit: Optional[int] = None, timestamp: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Load stored session metadata rows, newest first (see ABC)."""
        if not self._ensure_connected():
            return []

        query = (
            "SELECT timestamp, created_at, metadata "
            "FROM session_metadata WHERE environment = $1"
        )
        args: List[Any] = [self._env]
        if timestamp is not None:
            args.append(str(timestamp))
            query += f" AND timestamp = ${len(args)}"
        query += " ORDER BY timestamp DESC"
        if limit is not None:
            try:
                limit = max(0, int(limit))
            except (TypeError, ValueError):
                limit = None
            if limit is not None:
                args.append(limit)
                query += f" LIMIT ${len(args)}"

        try:
            rows = _sync(self._fetch(query, *args))
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error(
                "Error loading session metadata from Postgres: %s", exc)
            return []

        out: List[Dict[str, Any]] = []
        for row in rows:
            d = dict(row)
            created = d.get("created_at")
            if hasattr(created, "isoformat"):
                created = created.isoformat()
            out.append({
                "timestamp": d.get("timestamp"),
                "created_at": created,
                "metadata": _deserialize_metadata(d.get("metadata")),
            })
        return out

    # -- pending_signals (off-hours entry queue) ------------------------------

    def save_pending_signals(
        self, signals: List[Dict[str, Any]]
    ) -> bool:
        """Queue (or refresh) pending entry signals for the next market open.

        Upserts by (environment, symbol, direction): re-queueing the same
        symbol/direction refreshes the stored opportunity instead of
        duplicating it.

        Each signal dict needs: ``symbol``, ``direction``, ``opportunity``
        (JSON-serializable dict). Optional: ``strategy_name``, ``queued_at``
        (ISO string).
        """
        if not self._ensure_connected():
            logger.error("Postgres not connected — cannot save pending signals")
            return False

        if not signals:
            return True

        sql = (
            "INSERT INTO pending_signals "
            "(environment, symbol, direction, strategy_name, opportunity, "
            "status, reason, queued_at) "
            "VALUES ($1, $2, $3, $4, $5, 'queued', NULL, $6) "
            "ON CONFLICT (environment, symbol, direction) DO UPDATE SET "
            "strategy_name = EXCLUDED.strategy_name, "
            "opportunity = EXCLUDED.opportunity, "
            "status = 'queued', reason = NULL, queued_at = EXCLUDED.queued_at"
        )

        rows: List[tuple] = []
        for sig in signals:
            try:
                opp_json = json.dumps(
                    sig["opportunity"], default=_json_default)
            except (TypeError, ValueError) as exc:
                logger.error(
                    "Cannot serialize opportunity for %s: %s",
                    sig.get("symbol"), exc)
                continue
            queued_at = sig.get("queued_at")
            if isinstance(queued_at, str):
                try:
                    queued_at = datetime.fromisoformat(
                        queued_at.replace('Z', '+00:00'))
                except ValueError:
                    queued_at = None
            if queued_at is None:
                queued_at = datetime.now(timezone.utc)
            rows.append((
                self._env, sig["symbol"], sig.get("direction", "long"),
                sig.get("strategy_name"), opp_json,
                queued_at,
            ))

        if not rows:
            return False

        try:
            _sync(self._execute_many(sql, rows))
            logger.info("Saved %d pending signals to Postgres", len(rows))
            return True
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error("Error saving pending signals to Postgres: %s", exc)
            return False

    def load_pending_signals(
        self, status: str = "queued"
    ) -> List[Dict[str, Any]]:
        """Load pending signals for this environment with the given status."""
        if not self._ensure_connected():
            return []

        try:
            rows = _sync(self._fetch(
                "SELECT id, symbol, direction, strategy_name, opportunity, "
                "status, reason, queued_at FROM pending_signals "
                "WHERE environment = $1 AND status = $2 "
                "ORDER BY queued_at ASC",
                self._env, status,
            ))
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error(
                "Error loading pending signals from Postgres: %s", exc)
            return []

        out: List[Dict[str, Any]] = []
        for row in rows:
            d = dict(row)
            queued_at = d.get("queued_at")
            if hasattr(queued_at, "isoformat"):
                queued_at = queued_at.isoformat()
            out.append({
                "id": d.get("id"),
                "symbol": d.get("symbol"),
                "direction": d.get("direction", "long"),
                "strategy_name": d.get("strategy_name"),
                "opportunity": _deserialize_metadata(d.get("opportunity")),
                "status": d.get("status"),
                "reason": d.get("reason"),
                "queued_at": queued_at,
            })
        return out

    def resolve_pending_signals(
        self, ids: List[int], status: str, reason: Optional[str] = None
    ) -> bool:
        """Mark pending signals resolved (e.g. 'submitted' or 'expired')."""
        if not self._ensure_connected():
            logger.error(
                "Postgres not connected — cannot resolve pending signals")
            return False

        clean_ids = []
        for sig_id in ids:
            try:
                clean_ids.append(int(sig_id))
            except (TypeError, ValueError):
                continue
        if not clean_ids:
            return True

        placeholders = ", ".join(
            f"${i}" for i in range(4, 4 + len(clean_ids)))
        args = [self._env, status, reason, *clean_ids]
        try:
            _sync(self._execute(
                f"UPDATE pending_signals SET status = $2, reason = $3, "
                f"resolved_at = NOW() "
                f"WHERE environment = $1 AND id IN ({placeholders})",
                *args,
            ))
            logger.info(
                "Resolved %d pending signals as '%s'",
                len(clean_ids), status)
            return True
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error(
                "Error resolving pending signals in Postgres: %s", exc)
            return False

    # -- unsettled_entries (cancelled-but-unsettled entry watch list) ---------

    def save_unsettled_entries(self, entries: List[Dict[str, Any]]) -> bool:
        """Upsert unsettled-entry watch records by (environment, client_order_id).

        Each dict needs ``client_order_id`` and ``symbol``; ``order_id`` is
        optional. The whole dict is stored as JSON in ``entry``.
        """
        if not self._ensure_connected():
            logger.error(
                "Postgres not connected — cannot save unsettled entries")
            return False
        if not entries:
            return True

        sql = (
            "INSERT INTO unsettled_entries "
            "(environment, client_order_id, order_id, symbol, entry) "
            "VALUES ($1, $2, $3, $4, $5) "
            "ON CONFLICT (environment, client_order_id) DO UPDATE SET "
            "order_id = EXCLUDED.order_id, entry = EXCLUDED.entry"
        )
        rows: List[tuple] = []
        for e in entries:
            try:
                rows.append((
                    self._env, e["client_order_id"],
                    str(e["order_id"]) if e.get("order_id") else None,
                    e["symbol"], json.dumps(e, default=_json_default)))
            except (KeyError, TypeError, ValueError) as exc:
                logger.error("Cannot serialize unsettled entry: %s", exc)
        if not rows:
            return False
        try:
            _sync(self._execute_many(sql, rows))
            return True
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error("Error saving unsettled entries to Postgres: %s", exc)
            return False

    def load_unsettled_entries(self) -> List[Dict[str, Any]]:
        """Load all unsettled-entry watch records for this environment."""
        if not self._ensure_connected():
            return []
        try:
            rows = _sync(self._fetch(
                "SELECT entry FROM unsettled_entries "
                "WHERE environment = $1 ORDER BY first_seen ASC", self._env))
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error(
                "Error loading unsettled entries from Postgres: %s", exc)
            return []
        return [_deserialize_metadata(dict(r).get("entry")) for r in rows]

    def delete_unsettled_entries(self, client_order_ids: List[str]) -> bool:
        """Remove resolved unsettled-entry watch records."""
        if not self._ensure_connected():
            return False
        if not client_order_ids:
            return True
        placeholders = ", ".join(
            f"${i}" for i in range(2, 2 + len(client_order_ids)))
        try:
            _sync(self._execute(
                f"DELETE FROM unsettled_entries WHERE environment = $1 "
                f"AND client_order_id IN ({placeholders})",
                self._env, *client_order_ids))
            return True
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error(
                "Error deleting unsettled entries from Postgres: %s", exc)
            return False

    # -- position_metadata / closed_trades -----------------------------------

    def save_position_metadata(self, rows: List[Dict[str, Any]]) -> bool:
        """Upsert metadata rows by (environment, symbol)."""
        if not self._ensure_connected():
            logger.error("Postgres not connected — cannot save position metadata")
            return False
        if not rows:
            return True
        cols = POSITION_METADATA_FIELDS
        placeholders = ", ".join(f"${i}" for i in range(1, len(cols) + 2))
        updates = ", ".join(
            f"{c} = EXCLUDED.{c}" for c in cols if c != "symbol")
        sql = (
            "INSERT INTO position_metadata (environment, "
            + ", ".join(cols) + ") VALUES (" + placeholders + ") "
            "ON CONFLICT (environment, symbol) DO UPDATE SET "
            + updates + ", updated_at = NOW()"
        )
        tuples: List[tuple] = []
        for r in rows:
            tup: tuple = (self._env,)
            for c in cols:
                v = _coerce_param(c, r.get(c))
                if c == "strategy_name":
                    v = v or "unattributed"
                tup += (v,)
            tuples.append(tup)
        try:
            _sync(self._execute_many(sql, tuples))
            return True
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error("Error saving position metadata: %s", exc)
            return False

    def load_position_metadata(self) -> Optional[List[Dict[str, Any]]]:
        if not self._ensure_connected():
            return None
        try:
            rows = _sync(self._fetch(
                "SELECT " + ", ".join(POSITION_METADATA_FIELDS)
                + " FROM position_metadata WHERE environment = $1", self._env))
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error("Error loading position metadata: %s", exc)
            return None
        return [dict(r) for r in rows]

    def delete_position_metadata(self, symbols: List[str]) -> bool:
        if not self._ensure_connected():
            return False
        if not symbols:
            return True
        try:
            _sync(self._execute(
                "DELETE FROM position_metadata WHERE environment = $1 "
                "AND symbol = ANY($2::text[])", self._env, list(symbols)))
            return True
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error("Error deleting position metadata: %s", exc)
            return False

    def save_closed_trade(self, trade: Dict[str, Any]) -> bool:
        """Insert a closed trade once; duplicates (same dedup key) are ignored."""
        if not self._ensure_connected():
            logger.error("Postgres not connected — cannot save closed trade")
            return False
        cols = CLOSED_TRADE_FIELDS
        placeholders = ", ".join(f"${i}" for i in range(1, len(cols) + 3))
        sql = (
            "INSERT INTO closed_trades (environment, dedup_key, "
            + ", ".join(cols) + ") VALUES (" + placeholders + ") "
            "ON CONFLICT (environment, dedup_key) DO NOTHING"
        )
        vals: tuple = (self._env, closed_trade_key(trade))
        for c in cols:
            vals += (_coerce_param(c, trade.get(c)),)
        try:
            _sync(self._execute(sql, *vals))
            return True
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error("Error saving closed trade: %s", exc)
            return False

    def load_closed_trades(self, limit: int = 500) -> Optional[List[Dict[str, Any]]]:
        if not self._ensure_connected():
            return None
        try:
            rows = _sync(self._fetch(
                "SELECT " + ", ".join(CLOSED_TRADE_FIELDS)
                + " FROM closed_trades WHERE environment = $1 "
                "ORDER BY exit_date DESC NULLS LAST, id DESC LIMIT $2",
                self._env, int(limit)))
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error("Error loading closed trades: %s", exc)
            return None
        return [dict(r) for r in rows]

    def update_closed_trade_exit(self, dedup_key: str, exit_price: float,
                                 exit_date: Any, realized_return: Optional[float],
                                 exit_order_id: Optional[str]) -> bool:
        if not self._ensure_connected():
            return False
        try:
            status = _sync(self._execute(
                "UPDATE closed_trades SET exit_price = $3, exit_date = $4, "
                "realized_return = $5, exit_order_id = $6, "
                "exit_price_estimated = FALSE "
                "WHERE environment = $1 AND dedup_key = $2 "
                "AND exit_price_estimated IS TRUE",
                self._env, str(dedup_key),
                _coerce_param("exit_price", exit_price),
                _coerce_param("exit_date", exit_date),
                _coerce_param("realized_return", realized_return),
                _coerce_param("exit_order_id", exit_order_id)))
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error("Error updating closed trade %s: %s", dedup_key, exc)
            return False
        return str(status).strip().endswith(" 1")

    def find_snapshot_attribution(self, symbol: str, side: str,
                                  entry_price: float) -> Optional[Dict[str, Any]]:
        if not self._ensure_connected():
            return None
        try:
            rows = _sync(self._fetch(
                "SELECT strategy_name, client_order_id, order_id, rsi_period, "
                "rsi_lower, rsi_upper, alpha, entry_date, intraday, "
                "current_rsi, stop_loss_price, take_profit_price "
                "FROM position_snapshots "
                "WHERE environment = $1 AND symbol = $2 "
                "AND COALESCE(closed, FALSE) = FALSE "
                "AND COALESCE(side, CASE WHEN shares < 0 THEN 'short' "
                "    ELSE 'long' END) = $3 "
                "AND ABS(entry_price - $4) < 0.01 "
                "AND strategy_name IS NOT NULL "
                "AND strategy_name NOT IN ('', 'unattributed') "
                "AND created_at >= NOW() - INTERVAL '60 days' "
                "ORDER BY snapshot_timestamp DESC, id DESC LIMIT 1",
                self._env, str(symbol), str(side), float(entry_price)))
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error("Error looking up snapshot attribution for %s: %s",
                         symbol, exc)
            return None
        return dict(rows[0]) if rows else None

    # -- list_backtest_files -------------------------------------------------

    def list_backtest_files(self) -> List[str]:
        if not self._ensure_connected():
            return []

        try:
            rows = _sync(self._fetch(
                "SELECT DISTINCT run_timestamp FROM backtest_results "
                "WHERE environment = $1 ORDER BY run_timestamp DESC",
                self._env,
            ))
            # Return filenames in the canonical
            # backtest_results_{timestamp}.csv format
            return [f"backtest_results_{r['run_timestamp']}.csv" for r in rows]
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error("Error listing backtest files from Postgres: %s", exc)
            return []

    # -- list_position_files -------------------------------------------------

    def list_position_files(self) -> List[str]:
        if not self._ensure_connected():
            return []

        try:
            rows = _sync(self._fetch(
                "SELECT DISTINCT snapshot_timestamp FROM position_snapshots "
                "WHERE environment = $1 ORDER BY snapshot_timestamp DESC",
                self._env,
            ))
            return [f"positions_{r['snapshot_timestamp']}.csv" for r in rows]
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error("Error listing position files from Postgres: %s", exc)
            return []

    # -- load_position_entries -----------------------------------------------

    def load_position_entries(self, filename: str) -> pd.DataFrame:
        if not self._ensure_connected():
            logger.error("Postgres not connected — cannot load positions")
            return pd.DataFrame()

        ts = _filename_to_timestamp(filename)
        sql = (
            "SELECT " + ", ".join(_POSITION_COLS) + " "
            "FROM position_snapshots "
            "WHERE snapshot_timestamp = $1 AND environment = $2"
        )

        try:
            rows = _sync(self._fetch(sql, ts, self._env))
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error(
                "Error loading position entries from Postgres: %s", exc)
            return pd.DataFrame()

        if not rows:
            logger.error("Position snapshot %s not found", ts)
            return pd.DataFrame()

        df = pd.DataFrame([dict(r) for r in rows])
        # Parse date columns
        for col in ("entry_date", "exit_date"):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")

        logger.info(
            "Loaded %d position entries from Postgres (snapshot=%s)", len(df), ts)
        return df

    # -- get_latest_position_file --------------------------------------------

    def get_latest_position_file(self) -> Optional[str]:
        if not self._ensure_connected():
            return None

        try:
            rows = _sync(self._fetch(
                "SELECT snapshot_timestamp FROM position_snapshots "
                "WHERE environment = $1 "
                "ORDER BY snapshot_timestamp DESC LIMIT 1",
                self._env,
            ))
            if rows:
                return f"positions_{rows[0]['snapshot_timestamp']}.csv"
            return None
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error("Error getting latest position file: %s", exc)
            return None

    # -- get_latest_positions_df ---------------------------------------------

    def get_latest_positions_df(self, openPosition: bool | None = True) -> pd.DataFrame:
        """Load the latest position snapshot.

        Args:
            openPosition: True → open rows only, False → closed rows only,
                None → all rows unfiltered (used by the dashboard API).
        """
        latest_file = self.get_latest_position_file()
        if not latest_file:
            logger.warning("No position snapshots found in Postgres")
            return pd.DataFrame()

        df = self.load_position_entries(latest_file)
        if df.empty:
            return df

        if openPosition is None:
            return df

        if "closed" in df.columns:
            if openPosition:
                return df[df["closed"] != True]
            else:
                return df[df["closed"] == True]
        else:
            if not openPosition:
                logger.warning(
                    "Position snapshot '%s' is missing 'closed' column — "
                    "returning empty DataFrame for closed positions query.",
                    latest_file,
                )
                return pd.DataFrame()
            logger.info(
                "Position snapshot '%s' is missing 'closed' column — "
                "treating all rows as open (legacy format).",
                latest_file,
            )
            return df


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _filename_to_timestamp(filename: str) -> str:
    """Extract the YYYYMMDD_HHMMSS timestamp from a results filename.

    'backtest_results_20250610_170343.csv' -> '20250610_170343'
    'positions_20250610_170343.csv'          -> '20250610_170343'
    """
    # Strip prefix (e.g. 'backtest_results_' or 'positions_') and '.csv' suffix
    core = filename.rsplit(".csv", 1)[0]  # remove .csv
    # Find the last underscore — everything after it is the time part
    parts = core.rsplit("_", 1)
    if len(parts) == 2 and parts[1].isdigit() and len(parts[1]) == 6:
        # format: backtest_results_20250610_170343
        # We need the last two segments: _20250610_170343
        # Actually, the prefix can be multiple words like backtest_results
        # So let's find the pattern: YYYYMMDD_HHMMSS at the end
        import re
        m = re.search(r"(\d{8}_\d{6})$", core)
        if m:
            return m.group(1)
    return core


def _to_utc(dt) -> Optional[datetime]:
    """Convert a datetime to UTC-aware, or return None."""
    if dt is None:
        return None
    if isinstance(dt, pd.Timestamp):
        dt = dt.to_pydatetime()
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _round_dict(d: dict) -> dict:
    """Round all float values in a dict to 2 decimal places."""
    out: dict = {}
    for k, v in d.items():
        if isinstance(v, float):
            out[k] = round(v, 2)
        elif isinstance(v, dict):
            out[k] = _round_dict(v)
        elif isinstance(v, list):
            out[k] = [
                _round_dict(item) if isinstance(item, dict)
                else round(item, 2) if isinstance(item, float)
                else item
                for item in v
            ]
        else:
            out[k] = v
    return out
