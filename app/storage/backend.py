"""
Abstract storage backend interface.
All persistence operations (Postgres, etc.) must implement this ABC.
"""
import json
import logging
import math
import re
from abc import ABC, abstractmethod
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional

import pandas as pd

if TYPE_CHECKING:
    from config import Config
    from strategies.base import BacktestResult

logger = logging.getLogger(__name__)

# Ordered field list shared by all storage backends.
BACKTEST_FIELDS = [
    "symbol",
    "rsi_period",
    "rsi_lower",
    "rsi_upper",
    "total_return",
    "buy_and_hold_return",
    "alpha",
    "num_trades",
    "win_rate",
    "avg_trade_duration",
    "max_drawdown",
    "sharpe_ratio",
    "calmar_ratio",
    "composite_score",
    "direction",
    "profitable",
    "current_rsi",
    "strategy_name",
    "params",
]

# Run timestamps are stored as fixed-width ``YYYYMMDD_HHMMSS`` strings (e.g.
# '20260917_210855'), both as the Postgres ``run_timestamp`` column and inside
# backtest filenames (``backtest_results_20260917_210855.csv``).
# Because the format is fixed-width and big-endian, comparing two of these as
# strings is equivalent to comparing them chronologically — which is what makes
# the retention cutoff a plain ``run_timestamp < cutoff`` comparison.
RUN_TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S"
_RUN_TIMESTAMP_RE = re.compile(r"(\d{8}_\d{6})")


def parse_run_timestamp(value: Any) -> Optional[datetime]:
    """Extract the ``YYYYMMDD_HHMMSS`` run timestamp from a name or raw value.

    Accepts a bare timestamp ('20260917_210855') or a filename
    ('backtest_results_20260917_210855.csv'). Returns None when no parseable
    timestamp is present.
    """
    if value is None:
        return None
    match = _RUN_TIMESTAMP_RE.search(str(value))
    if not match:
        return None
    try:
        return datetime.strptime(match.group(1), RUN_TIMESTAMP_FORMAT)
    except ValueError:
        return None


def retention_cutoff_timestamp(retention_days: int,
                               now: Optional[datetime] = None) -> str:
    """Return the ``YYYYMMDD_HHMMSS`` cutoff for a retention window.

    Anything with a run timestamp strictly *before* this value is expired.
    """
    reference = now or datetime.now()
    return (reference - timedelta(days=retention_days)).strftime(
        RUN_TIMESTAMP_FORMAT)


POSITION_FIELDS = [
    "symbol",
    "shares",
    "entry_price",
    "current_price",
    "current_rsi",
    "entry_date",
    "rsi_period",
    "rsi_lower",
    "rsi_upper",
    "alpha",
    "stop_loss_price",
    "take_profit_price",
    "closed",
    "exit_date",
    "exit_price",
    "realized_return",
    "exit_reason",
    "side",
    "order_id",
    "client_order_id",
    "strategy_name",
    "intraday",
]


# Per-open-position metadata the broker cannot know (strategy attribution,
# intended SL/TP, entry order ids).  Keyed by (environment, symbol).  The broker
# is the source of truth for *whether* a position is open and its size/price;
# this table only decorates broker positions.  ``side``/``quantity``/
# ``entry_price`` are informational (last seen) and are used only to account for
# the trade when the broker later no longer holds the symbol.
POSITION_METADATA_FIELDS = [
    "symbol",
    "strategy_name",
    "rsi_period",
    "rsi_lower",
    "rsi_upper",
    "alpha",
    "composite_score",
    "stop_loss_price",
    "take_profit_price",
    "intraday",
    "entry_client_order_id",
    "entry_order_id",
    "entry_date",
    "current_rsi",
    "side",
    "quantity",
    "entry_price",
]

# One row per completed round trip, written exactly once.
CLOSED_TRADE_FIELDS = [
    "symbol",
    "side",
    "quantity",
    "entry_price",
    "exit_price",
    "entry_date",
    "exit_date",
    "realized_return",
    "exit_reason",
    "exit_price_estimated",
    "strategy_name",
    "entry_client_order_id",
    "exit_order_id",
]


_TRIM_MARK = ":trim:"


def closed_trade_key(trade: Mapping[str, Any]) -> str:
    """Stable dedup key for a closed trade.

    The entry client_order_id when known, else ``symbol|side|entry_date``
    (UTC, second precision).  Deliberately excludes the exit time so a retried
    write of an *estimated* exit cannot create a second row.
    """
    cid = trade.get("entry_client_order_id")
    if cid is not None and str(cid).strip().lower() not in (
            "", "nan", "nat", "none", "<na>"):
        return str(cid).strip()
    entry = _safe_datetime(trade.get("entry_date"))
    entry_txt = ""
    if entry:
        try:
            ts = pd.Timestamp(entry)
            ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert(
                "UTC")
            entry_txt = ts.strftime("%Y-%m-%dT%H:%M:%S")
        except (TypeError, ValueError):
            entry_txt = ""
    return "%s|%s|%s" % (trade.get("symbol"), trade.get("side") or "long",
                         entry_txt)


def trim_entry_id(entry_id: Any, exit_order_id: Any) -> str:
    """``entry_client_order_id`` of a partial sale's closed_trades row.

    Unique per exit order, which keeps the row apart from the final close.
    """
    return f"{entry_id}{_TRIM_MARK}{exit_order_id}"


def is_trim_row(trade: Mapping[str, Any]) -> bool:
    """True for a partial sale; the position it came from stayed open."""
    return _TRIM_MARK in str(trade.get("entry_client_order_id") or "")


def _safe_round(value: Any, ndigits: int = 2) -> Any:
    """Round a numeric value safely (passes through non-numerics like Mock).

    Non-finite floats (NaN/Infinity) are normalized to None so they never
    reach a JSON/CSV serializer, which would emit invalid ``NaN`` literals.
    """
    if value is None:
        return None
    try:
        result = round(float(value), ndigits)
    except (TypeError, ValueError):
        return value
    if isinstance(result, float) and not math.isfinite(result):
        return None
    return result


def _safe_bool(value: Any) -> Optional[bool]:
    """Coerce numpy bools (``np.True_``/``np.False_``) to native Python bool.

    asyncpg rejects numpy bool scalars for BOOLEAN columns ("a boolean is
    required"), and pandas/numpy comparisons in the strategy layer produce
    them. ``None`` passes through so nullable BOOLEAN columns stay NULL.
    """
    if value is None:
        return None
    return bool(value)


def _safe_str(value: Any) -> Optional[str]:
    """Coerce scalar identifiers (e.g. ``uuid.UUID``) to ``str``.

    Alpaca's SDK returns ``UUID`` objects for order ids, which asyncpg rejects
    for TEXT columns ("expected str, got UUID"). ``None`` and pandas/NumPy
    missing-value sentinels (``pd.NA``, ``pd.NaT``, ``float("nan")``) map to
    ``None`` so nullable TEXT columns (e.g. ``order_id``/``client_order_id``)
    stay NULL instead of being written as the literal string ``"nan"``.
    """
    value = _coerce_na_to_none(value)
    if value is None:
        return None
    text = str(value).strip()
    # Guard against stringified missing sentinels (``str(pd.NA)`` -> "<NA>")
    # and any "nan"/"none" strings already persisted upstream.
    if not text or text.lower() in ("nan", "nat", "none", "<na>"):
        return None
    return text


def _safe_datetime(value: Any) -> Optional[datetime]:
    """Coerce timestamps to a tz-aware ``datetime`` (UTC) or ``None``.

    asyncpg rejects tz-naive ``datetime``/pandas ``Timestamp`` values for
    TIMESTAMPTZ columns ("Cannot convert tz-naive Timestamp, use tz_localize").
    Alpaca/session timestamps are UTC, so naive values are localized to UTC;
    ``pd.NaT`` and ``None`` become NULL.
    """
    if value is None or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        value = value.to_pydatetime()
    if not isinstance(value, datetime):
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value


def _coerce_na_to_none(value: Any) -> Any:
    """Map pandas/NumPy missing-value sentinels to ``None``.

    pandas' nullable ``StringDtype`` stores ``None`` as ``pd.NA``, which
    ``DataFrame.to_dict(orient="records")`` re-materializes as ``float("nan")``.
    asyncpg then rejects that float for TEXT columns ("expected str, got
    float"). Normalizing missing sentinels (``pd.NA``, ``pd.NaT``, and
    non-finite floats) to ``None`` keeps nullable columns NULL.
    """
    if value is None:
        return None
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def clean_record_for_save(record: Mapping[str, Any]) -> Dict[str, Any]:
    """Return a copy of ``record`` with missing-value sentinels mapped to None.

    Applied to records produced from a pandas DataFrame (which can re-introduce
    ``float("nan")`` for nullable TEXT columns) before they reach asyncpg.
    """
    return {key: _coerce_na_to_none(value) for key, value in record.items()}


def _serialize_params(params: Any) -> Optional[str]:
    """Serialize strategy params to a JSON string (None when empty/unserializable).

    Defensive: tolerates Mock objects (storage tests) and non-serializable
    values by returning None instead of raising.
    """
    if params is None:
        return None
    try:
        return json.dumps(params) if params else None
    except (TypeError, ValueError):
        return None


def backtest_result_to_dict(result: "BacktestResult") -> Dict[str, Any]:
    """Convert a BacktestResult to a flat, rounded dict for serialization.

    The legacy ``rsi_*``/``current_rsi`` DB columns are still populated (the
    existing table schema requires them) but derived from ``result.params`` —
    the strategy-agnostic source of truth on BacktestResult.
    """
    params = result.params or {}
    rsi_period = params.get("rsi_period")
    rsi_lower = params.get("rsi_lower")
    rsi_upper = params.get("rsi_upper")
    return {
        "symbol": result.symbol,
        "rsi_period": int(rsi_period) if rsi_period is not None else 0,
        "rsi_lower": int(rsi_lower) if rsi_lower is not None else 0,
        "rsi_upper": int(rsi_upper) if rsi_upper is not None else 0,
        "total_return": _safe_round(result.total_return),
        "buy_and_hold_return": _safe_round(result.buy_and_hold_return),
        "alpha": _safe_round(result.alpha),
        "num_trades": result.num_trades,
        "win_rate": _safe_round(result.win_rate),
        "avg_trade_duration": _safe_round(result.avg_trade_duration),
        "max_drawdown": _safe_round(result.max_drawdown),
        "sharpe_ratio": _safe_round(result.sharpe_ratio),
        "calmar_ratio": _safe_round(result.calmar_ratio),
        "composite_score": _safe_round(result.composite_score),
        "direction": result.direction,
        "profitable": _safe_bool(result.profitable),
        "current_rsi": _safe_round(params.get("current_rsi")),
        "strategy_name": result.strategy_name,
        "params": _serialize_params(result.params),
    }


def _num(value: Any, default: float = 0.0) -> float:
    """float(value), or ``default`` for None / NaN / unparseable values."""
    if value is None:
        return default
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(result) else result


def dict_to_backtest_result(d: Dict[str, Any]) -> "BacktestResult":
    """Reconstruct a BacktestResult from a flat dict (CSV row / DB row)."""
    from strategies.base import BacktestResult  # pylint: disable=import-outside-toplevel

    params = _deserialize_params(d.get("params"))
    # Legacy rows: params column may be empty — fall back to the rsi_* columns.
    if not params:
        params = {
            "rsi_period": int(d.get("rsi_period", 0) or 0),
            "rsi_lower": int(d.get("rsi_lower", 0) or 0),
            "rsi_upper": int(d.get("rsi_upper", 0) or 0),
            "direction": str(d.get("direction", "long")),
        }
        if d.get("current_rsi") is not None:
            params["current_rsi"] = float(d["current_rsi"])
    return BacktestResult(
        symbol=str(d["symbol"]),
        total_return=_num(d.get("total_return")),
        buy_and_hold_return=_num(d.get("buy_and_hold_return")),
        alpha=_num(d.get("alpha")),
        num_trades=int(_num(d.get("num_trades"))),
        win_rate=_num(d.get("win_rate")),
        avg_trade_duration=_num(d.get("avg_trade_duration")),
        max_drawdown=_num(d.get("max_drawdown")),
        sharpe_ratio=_num(d.get("sharpe_ratio")),
        # Saved as NULL when non-finite (e.g. calmar with zero drawdown).
        calmar_ratio=_num(d.get("calmar_ratio")),
        composite_score=_num(d.get("composite_score")),
        direction=str(d.get("direction", "long")),
        profitable=bool(d.get("profitable")),
        strategy_name=str(d.get("strategy_name", "rsi_mean_reversion")),
        params=params,
    )


def _deserialize_params(raw: Any) -> Dict[str, Any]:
    """Deserialize the ``params`` column (JSON string or dict) safely."""
    if raw is None:
        return {}
    if isinstance(raw, float) and pd.isna(raw):
        return {}
    if isinstance(raw, str):
        if not raw.strip():
            return {}
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    if isinstance(raw, dict):
        return raw
    return {}


def normalize_position_for_save(pos: Any) -> Dict[str, Any]:
    """Normalize a single Position object into a flat dict for serialization.

    Computes exit_price and realized_return when the position is closed,
    and returns all POSITION_FIELDS populated.
    """
    exit_price = getattr(pos, "exit_price", None)
    if exit_price is None and getattr(pos, "closed", False):
        exit_price = getattr(pos, "current_price", None)

    realized_return = getattr(pos, "realized_return", None)
    if realized_return is None and getattr(pos, "closed", False) and getattr(pos, "entry_price", None):
        if exit_price is not None:
            ep = pos.entry_price
            side = getattr(pos, "side", "long")
            if side == "short":
                realized_return = (ep - exit_price) / ep
            else:
                realized_return = (exit_price - ep) / ep

    return {
        "symbol": pos.symbol,
        "shares": pos.quantity,
        "entry_price": pos.entry_price,
        "current_price": pos.current_price,
        "current_rsi": pos.current_rsi,
        "entry_date": _safe_datetime(getattr(pos, "entry_date", None)),
        "rsi_period": pos.rsi_period,
        "rsi_lower": pos.rsi_lower,
        "rsi_upper": pos.rsi_upper,
        "alpha": pos.alpha,
        "stop_loss_price": pos.stop_loss_price,
        "take_profit_price": pos.take_profit_price,
        "closed": _safe_bool(getattr(pos, "closed", False)),
        "exit_date": _safe_datetime(getattr(pos, "exit_date", None)),
        "exit_price": exit_price,
        "realized_return": realized_return,
        "exit_reason": _safe_str(getattr(pos, "exit_reason", None)),
        "side": getattr(pos, "side", "long"),
        "order_id": _safe_str(getattr(pos, "order_id", None)),
        "client_order_id": _safe_str(getattr(pos, "client_order_id", None)),
        "strategy_name": getattr(pos, "strategy_name", "rsi_mean_reversion"),
        "intraday": bool(getattr(pos, "intraday", False)),
    }


ORDER_FIELDS = [
    "client_order_id",
    "order_id",
    "symbol",
    "side",
    "qty",
    "order_type",
    "order_class",
    "status",
    "stop_price",
    "limit_price",
    "submitted_at",
    "filled_at",
    "leg",
]


STRATEGY_PERFORMANCE_FIELDS = [
    "snapshot_date",
    "strategy_name",
    "equity",
    "allocation_weight",
    "budget_notional",
    "open_positions",
    "open_market_value",
    "unrealized_pnl",
    "realized_pnl",
]


# One row per strategy per ISO week, written once by the weekly evaluation
# (app/evaluation).  ``details`` is JSON with every input behind the decision.
STRATEGY_EVALUATION_FIELDS = [
    "iso_week",
    "data_before",
    "strategy_name",
    "mode",
    "status",
    "reason",
    "n_trades",
    "n_excluded",
    "win_rate",
    "expected_win_rate",
    "mean_return",
    "expected_mean_return",
    "shrunk_return",
    "evidence",
    "multiplier",
    "base_weight",
    "recommended_weight",
    "applied_weight",
    "details",
]


def normalize_strategy_performance_record(record: Mapping[str, Any]) -> Dict[str, Any]:
    """Normalize one per-strategy daily performance row for serialization.

    ``snapshot_date`` is a fixed-width ``YYYY-MM-DD`` string so string ordering
    equals chronological ordering (used for ORDER BY and for upserting by
    (environment, snapshot_date, strategy_name)).
    """
    out: Dict[str, Any] = {}
    for field in STRATEGY_PERFORMANCE_FIELDS:
        value = record.get(field)
        if field == "snapshot_date":
            out[field] = _safe_str(value)
        elif field == "strategy_name":
            out[field] = _safe_str(value) or "rsi_mean_reversion"
        elif field == "open_positions":
            try:
                out[field] = int(value or 0)
            except (TypeError, ValueError):
                out[field] = 0
        else:
            out[field] = _safe_round(value, 4)
    return out


def _parse_optional_datetime(value: Any) -> Optional[datetime]:
    """Parse a possibly-datetime/None/NaN value into a datetime or None."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, float) and pd.isna(value):
        return None
    text = str(value).strip()
    if not text or text.lower() in ("nan", "nat", "none"):
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None


def order_to_dict(order: Any) -> Dict[str, Any]:
    """Convert an Order to a flat, serializable dict."""
    return {
        "client_order_id": _safe_str(getattr(order, "client_order_id", None)),
        "order_id": _safe_str(getattr(order, "order_id", None)),
        "symbol": getattr(order, "symbol", None),
        "side": getattr(order, "side", None),
        "qty": _safe_round(getattr(order, "qty", None)),
        "order_type": getattr(order, "order_type", None),
        "order_class": getattr(order, "order_class", None),
        "status": getattr(order, "status", None),
        "stop_price": _safe_round(getattr(order, "stop_price", None)),
        "limit_price": _safe_round(getattr(order, "limit_price", None)),
        "submitted_at": _safe_datetime(getattr(order, "submitted_at", None)),
        "filled_at": _safe_datetime(getattr(order, "filled_at", None)),
        "leg": getattr(order, "leg", None),
    }


def dict_to_order(d: Dict[str, Any]) -> "Order":
    """Reconstruct an Order from a flat dict (CSV row / DB row)."""
    from order import Order  # pylint: disable=import-outside-toplevel

    def _opt_float(v: Any) -> Optional[float]:
        if v is None:
            return None
        if isinstance(v, float) and pd.isna(v):
            return None
        return float(v)

    return Order(
        client_order_id=str(d.get("client_order_id") or ""),
        symbol=str(d.get("symbol") or ""),
        side=str(d.get("side") or ""),
        qty=float(d.get("qty") or 0),
        order_type=str(d.get("order_type") or "market"),
        order_class=str(d.get("order_class") or "simple"),
        status=str(d.get("status") or "new"),
        order_id=d.get("order_id") or None,
        stop_price=_opt_float(d.get("stop_price")),
        limit_price=_opt_float(d.get("limit_price")),
        submitted_at=_parse_optional_datetime(d.get("submitted_at")),
        filled_at=_parse_optional_datetime(d.get("filled_at")),
        leg=d.get("leg") or None,
    )


class StorageBackend(ABC):
    """Abstract base class for all storage backends (Postgres, etc.)."""

    @abstractmethod
    def save_backtest_results(
        self, results: "List[BacktestResult]", timestamp: Optional[str] = None
    ) -> bool:
        """Save backtest results to the backend."""

    @abstractmethod
    def load_backtest_results(self, filename: str) -> "List[BacktestResult]":
        """Load backtest results from the backend."""

    @abstractmethod
    def save_positions(
        self,
        positions_data,
        _run_number: Optional[int] = None,
        timestamp: Optional[str] = None,
    ) -> bool:
        """Save positions snapshot to the backend."""

    @abstractmethod
    def save_metadata(
        self, metadata: dict, timestamp: Optional[str] = None
    ) -> bool:
        """Save session metadata to the backend."""

    @abstractmethod
    def list_backtest_files(self) -> List[str]:
        """List all backtest file identifiers in the backend."""

    @abstractmethod
    def list_position_files(self) -> List[str]:
        """List all position file identifiers in the backend."""

    @abstractmethod
    def load_position_entries(self, filename: str) -> pd.DataFrame:
        """Load position entries from a specific file in the backend."""

    @abstractmethod
    def get_latest_position_file(self) -> Optional[str]:
        """Get the most recent position file identifier."""

    @abstractmethod
    def get_latest_positions_df(self, openPosition: bool | None = True) -> pd.DataFrame:
        """Get the most recent position DataFrame.

        ``openPosition=True`` → open rows, ``False`` → closed rows,
        ``None`` → all rows unfiltered.
        """

    def prune_backtest_results(self, retention_days: int) -> int:
        """Delete backtest results older than ``retention_days`` days.

        Called at the end of every backtest run so the results store cannot
        grow without bound. Returns the number of rows/files deleted.

        ``retention_days`` <= 0 (or None) disables pruning. Backends that
        cannot enforce retention inherit this no-op.
        """
        return 0

    def save_orders(self, orders, timestamp: Optional[str] = None) -> bool:
        """Persist broker orders. Default no-op; backends may override."""
        return False

    def save_strategy_performance(
        self, records: List[Dict[str, Any]],
        snapshot_date: Optional[str] = None,
    ) -> bool:
        """Upsert one per-strategy performance row per strategy for a day.

        ``records`` items carry the STRATEGY_PERFORMANCE_FIELDS; the
        ``snapshot_date`` column comes from the argument (or each record).
        Default no-op; backends may override.
        """
        return False

    def load_strategy_performance(
        self, strategy_name: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Load per-strategy daily performance rows (chronological)."""
        return []

    def save_strategy_evaluations(self, rows: List[Dict[str, Any]]) -> bool:
        """Record one weekly evaluation (STRATEGY_EVALUATION_FIELDS per row).

        A stored week is never overwritten, so decisions stay auditable.
        Default no-op; backends may override.
        """
        return False

    def load_strategy_evaluations(
        self, weeks: int = 1
    ) -> Optional[List[Dict[str, Any]]]:
        """Rows of the most recent ``weeks`` evaluated weeks, newest first.

        ``None`` means "could not read" (or unsupported), ``[]`` "none yet".
        """
        return None

    def load_session_metadata(
        self, limit: Optional[int] = None,
        timestamp: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Load stored session metadata rows, newest first.

        Powers the dashboard "Run Activity → Run history" view. Each entry is
        ``{'timestamp': str, 'created_at': str | None, 'metadata': dict}``.
        ``limit`` caps the number of runs returned; ``timestamp`` narrows the
        result to a single run. Default no-op; backends may override.
        """
        return []

    def load_orders(
        self, symbol: Optional[str] = None, status: Optional[str] = None
    ) -> List[Any]:
        """Load persisted orders. Default returns an empty list."""
        return []

    # -- pending_signals (off-hours entry queue) ------------------------------

    def save_pending_signals(
        self, signals: List[Dict[str, Any]]
    ) -> bool:
        """Queue entry signals for submission at the next market open.

        Each signal dict: ``symbol``, ``direction`` ('long'|'short'),
        ``opportunity`` (serializable dict), optional ``strategy_name``,
        ``queued_at``. Upserts by (environment, symbol, direction) so a
        re-queued symbol refreshes its stored opportunity instead of
        duplicating. Default no-op.
        """
        return False

    def load_pending_signals(
        self, status: str = "queued"
    ) -> List[Dict[str, Any]]:
        """Load queued pending signals for this environment. Default no-op."""
        return []

    def resolve_pending_signals(
        self, ids: List[int], status: str, reason: Optional[str] = None
    ) -> bool:
        """Mark pending signals resolved ('submitted'/'expired'). Default no-op."""
        return False

    # -- unsettled_entries (cancelled-but-unsettled entry watch list) ---------

    def save_unsettled_entries(self, entries: List[Dict[str, Any]]) -> bool:
        """Persist unsettled-entry watch records (upsert by client_order_id).
        Default no-op."""
        return False

    def load_unsettled_entries(self) -> List[Dict[str, Any]]:
        """Load unsettled-entry watch records. Default no-op."""
        return []

    def delete_unsettled_entries(self, client_order_ids: List[str]) -> bool:
        """Delete resolved unsettled-entry records. Default no-op."""
        return False

    # -- position_metadata / closed_trades (broker is the source of truth for
    #    OPEN positions; these tables only decorate / archive) ---------------

    def save_position_metadata(self, rows: List[Dict[str, Any]]) -> bool:
        """Upsert metadata rows (POSITION_METADATA_FIELDS) by symbol. Default no-op."""
        return False

    def load_position_metadata(self) -> Optional[List[Dict[str, Any]]]:
        """Load metadata rows for this environment.

        Returns ``None`` (not ``[]``) when the store is unavailable or the
        query failed, so callers can tell "no metadata" from "could not read".
        """
        return None

    def delete_position_metadata(self, symbols: List[str]) -> bool:
        """Delete metadata rows by symbol. Default no-op."""
        return False

    def save_closed_trade(self, trade: Dict[str, Any]) -> bool:
        """Insert one closed trade (CLOSED_TRADE_FIELDS), ignoring duplicates
        by ``closed_trade_key``.  Returns True when persisted (or already
        present).  Default no-op."""
        return False

    def load_closed_trades(self, limit: int = 500) -> Optional[List[Dict[str, Any]]]:
        """Most recent closed trades (newest exit first); ``None`` on failure."""
        return None

    def update_closed_trade_exit(self, dedup_key: str, exit_price: float,
                                 exit_date: Any, realized_return: Optional[float],
                                 exit_order_id: Optional[str]) -> bool:
        """Replace an ESTIMATED exit with a confirmed fill (clears
        ``exit_price_estimated``).  Rows with a confirmed exit are never
        touched.  Returns True when a row was updated.  Default no-op."""
        return False

    def find_snapshot_attribution(self, symbol: str, side: str,
                                  entry_price: float) -> Optional[Dict[str, Any]]:
        """Most recent OPEN position_snapshots row for ``symbol`` with this side
        and entry price (within a cent) and a real strategy name, or None.

        Used only to recover attribution for a broker position whose metadata
        write failed; snapshots never decide what is open.  Default no-op."""
        return None

    def get_open_orders_stored(self, symbol: Optional[str] = None) -> List[Any]:
        """Load persisted orders that are not in a terminal status."""
        return [
            o for o in self.load_orders(symbol)
            if not getattr(o, "is_terminal", False)
        ]

    @staticmethod
    def create(config: "Config") -> "StorageBackend":
        """Factory: return the correct StorageBackend for the active config."""
        backend = getattr(config, "STORAGE_BACKEND", "postgres")

        if backend == "postgres":
            from storage.postgres import (  # pylint: disable=import-outside-toplevel
                PostgresStorage,
            )
            return PostgresStorage()

        raise ValueError(
            f"Unknown STORAGE_BACKEND '{backend}'. Expected 'postgres'."
        )

    def is_available(self) -> bool:
        """True if the backend can read and write right now.

        The trading engine refuses NEW entries while this is False, since an
        entry it cannot record loses its strategy attribution.  Default True
        so test doubles need no changes.
        """
        return True

    # ------------------------------------------------------------------
    # Optional DB-browse support (used by the dashboard "Database" tab).
    #
    # Concrete methods with safe defaults so test mocks need no changes.
    # ------------------------------------------------------------------

    def db_browse_enabled(self) -> bool:
        """True if the backend supports browsing tables (dashboard DB tab)."""
        return False

    def db_list_tables(self) -> List[str]:
        """List browsable table names. Default: none."""
        return []

    def db_fetch_table(
        self, table: str, limit: int = 100, offset: int = 0
    ) -> Dict[str, Any]:
        """Fetch a page of rows from ``table``.

        Returns a dict with ``rows``, ``columns``, ``total``, ``limit``,
        ``offset``. Raises ValueError for unknown tables.
        """
        raise NotImplementedError(
            "This storage backend does not support table browsing")
