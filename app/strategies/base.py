"""
Strategy interface and shared types for the multi-strategy framework.

Phase B of MULTI_STRATEGY_PLAN.md: defines the ``Strategy`` base class every
strategy implements, plus the shared data types (``BacktestResult``, which
moved here from ``strategy.py``, ``LiveSignal``, and ``StrategyContext``).

"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd


@dataclass
class BacktestResult:
    """Result of a single backtest run.

    Strategy-agnostic: strategy-specific values (e.g. ``rsi_period`` for the
    RSI strategy) live in the ``params`` dict. Shared layers (engine, storage,
    walk-forward, UI) must read strategy specifics via ``params``.
    """
    symbol: str
    total_return: float = 0.0
    buy_and_hold_return: float = 0.0
    alpha: float = 0.0
    num_trades: int = 0
    win_rate: float = 0.0
    avg_trade_duration: float = 0.0
    max_drawdown: float = 0.0
    sharpe_ratio: float = 0.0
    profitable: bool = True
    calmar_ratio: float = 0.0
    composite_score: float = 0.0
    # Trade details (per-trade entries) — optional
    trade_details: Optional[List[Dict]] = None
    direction: str = "long"
    # Owning strategy (registry key) and exact params used for this run.
    # Defaults to the legacy RSI strategy so existing persisted rows and
    # callers stay backward compatible (see MULTI_STRATEGY_PLAN.md Phase A).
    strategy_name: str = "rsi_mean_reversion"
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LiveSignal:
    """A live trading signal emitted by a strategy (consumed by the engine).

    Generalizes ``TradingOpportunity``: strategy-specific fields live in
    ``extra``; the engine only interprets the common fields below.
    """
    symbol: str
    direction: str = "long"
    entry_price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    backtest_return: float = 0.0
    alpha: float = 0.0
    win_rate: float = 0.0
    composite_score: float = 0.0
    num_trades: int = 0
    strategy_name: str = "rsi_mean_reversion"
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StrategyContext:
    """Read-only per-cycle context handed to strategies at signal time.

    Injected by the engine (Phase C). Strategies must not mutate it.
    """
    data_provider: Any = None
    positions_manager: Any = None
    config: Any = None
    as_of: Any = None
    ohlcv_cache: Dict[str, pd.DataFrame] = field(default_factory=dict)
    # Backtest results for THIS strategy (the engine groups by strategy_name).
    strategy_results: List["BacktestResult"] = field(default_factory=list)


@dataclass
class RebalancePlan:
    """Target changes from a ``portfolio`` strategy (see ``execution_style``).

    The engine sells ``exits`` (symbol, reason) first, then buys ``entries``
    in order until ``slots`` positions are held, each sized at
    ``budget * (1 - min_cash_pct) / slots``. Entries carry no stop/take-profit:
    portfolio strategies manage their own exits at rebalance.
    """
    strategy_name: str
    exits: List[tuple] = field(default_factory=list)
    entries: List[LiveSignal] = field(default_factory=list)
    slots: int = 5
    min_cash_pct: float = 0.10
    notes: Dict[str, Any] = field(default_factory=dict)
    # Optional symbol -> fraction of the strategy budget. Existing holdings
    # are resized toward it when they drift outside the no-trade band.
    targets: Optional[Dict[str, float]] = None


class Strategy(ABC):
    """Base class for all trading strategies.

    A strategy owns its signal math, its parameter search space, and (via
    :meth:`optimize`) optionally its own grid-search procedure. The optimizer,
    engine, storage, and UI are strategy-agnostic and operate through this
    interface.
    """

    # Registry key (must be unique, stable, and config-friendly).
    name: str = "base"
    # "session" (daily) | "bar_loop" (intraday, Phase D) | "portfolio"
    # (periodic rebalance of a ranked basket: see ``rebalance_plan``; executed
    # on the first RTH tick, exempt from SL/TP brackets and MAX_HOLD_DAYS).
    execution_style: str = "session"
    # Bar timeframe for bar_loop strategies, e.g. "5m".
    bar_size: Optional[str] = None
    # Historical bar timeframe this strategy's backtest should fetch, e.g.
    # "5m". None means daily bars (the framework default).
    data_timeframe: Optional[str] = None
    # Alpaca adjustment policy for backtest data. None means the provider
    # default (``Adjustment.ALL``). Intraday strategies should use
    # ``Adjustment.SPLIT`` so dividend gap-fills don't corrupt bar signals.
    data_adjustment: Any = None
    # True when :meth:`backtest` accepts ``trade_start``: bars before it only
    # warm up indicators. Walk-forward needs it to keep warm-up trades out of
    # out-of-sample results.
    supports_trade_start: bool = False

    @classmethod
    def create(cls) -> "Strategy":
        """Instantiate the strategy with defaults (registry convenience)."""
        return cls()

    @abstractmethod
    def backtest(
        self,
        data: pd.DataFrame,
        symbol: str,
        initial_cash: float = 10000,
        prepared: Any = None,
        **params: Any,
    ) -> BacktestResult:
        """Run a vectorized backtest.

        ``params`` override constructor defaults (used by grid search);
        ``prepared`` is an optional strategy-specific precomputation produced
        by :meth:`prepare` (e.g. an indicator cache) to avoid recomputing
        shared work per grid combo.
        """

    def get_param_grid(self, direction: str = "long") -> List[Dict[str, Any]]:
        """Parameter search space for optimization.

        Default: a single point (no search) using constructor defaults.
        """
        return [{"direction": direction}]

    def prepare(self, data: pd.DataFrame) -> Optional[Any]:
        """Optional shared precomputation across grid combos. Default: none."""
        return None

    def optimize(
        self,
        data: pd.DataFrame,
        symbol: str,
        direction: str = "long",
        initial_cash: float = 10000,
    ) -> Optional[BacktestResult]:
        """Default generic grid-search over :meth:`get_param_grid`.

        Runs every combo, z-scores the stage pool, and returns the best
        profitable result (composite_score set). Strategies with specialized
        search procedures (e.g. RSI's two-stage search + per-period RSI cache)
        override this.
        """
        import zscore  # pylint: disable=import-outside-toplevel,redefined-outer-name,reimported

        grid = self.get_param_grid(direction)
        if not grid:
            return None

        prepared = self.prepare(data)
        results = [
            self.backtest(data, symbol, initial_cash, prepared=prepared, **p)
            for p in grid
        ]
        # compute_stage_zscores expects (result, period, lower, upper) tuples;
        # it only reads item[0], so dummy ints are fine for the generic path.
        zscores = zscore.compute_stage_zscores(
            [(r, 0, 0, 0) for r in results])

        best: Optional[BacktestResult] = None
        best_score = -float("inf")
        for result, score in zip(results, zscores):
            if result.profitable and score > best_score:
                best, best_score = result, score
        if best is not None:
            best.composite_score = best_score
        return best

    def warmup_days(self) -> int:
        """Calendar days of extra history to fetch before the backtest window.

        Override to match the strategy's longest indicator lookback.
        """
        return 30

    def symbol_universe(self) -> Optional[List[str]]:
        """Symbols this strategy should be backtested on.

        Default: ``None``, meaning use the engine's global universe. Strategies
        that trade a fixed or derived set (e.g. the underlying stocks of
        leveraged ETFs) return their own list here; the backtest loop
        substitutes it for the global universe.
        """
        return None

    def build_consolidated_trades(
        self, results: List[BacktestResult]
    ) -> pd.DataFrame:
        """Build a consolidated trade DataFrame from result.trade_details.

        Default implementation; strategies may override for extra columns.
        """
        all_trades = []
        for result in results:
            for trade in (result.trade_details or []):
                all_trades.append({
                    "symbol": result.symbol,
                    "strategy_name": result.strategy_name,
                    "params": result.params,
                    "entry_date": trade.get("entry_date"),
                    "entry_price": trade.get("entry_price"),
                    "exit_date": trade.get("exit_date"),
                    "exit_price": trade.get("exit_price"),
                    "return": trade.get("return"),
                    "duration": trade.get("duration"),
                    "exit_reason": trade.get("exit_reason", "unknown"),
                    "direction": trade.get("direction", result.direction),
                })
        return pd.DataFrame(all_trades)

    def evaluate_live_signals(self, ctx: StrategyContext) -> List[LiveSignal]:
        """Evaluate live signals (Phase C engine hook). Default: no signals."""
        return []

    def is_rebalance_due(self, as_of: Any) -> bool:
        """``portfolio`` strategies: True when ``as_of`` is a rebalance session."""
        return False

    def rebalance_plan(self, ctx: StrategyContext) -> Optional[RebalancePlan]:
        """``portfolio`` strategies: exits/entries for this rebalance. Default: none."""
        return None

    def placebo_p_value(
        self,
        data: pd.DataFrame,
        params: Dict[str, Any],
        alpha: float,
        num_trades: int,
        n_draws: int = 2000,
    ) -> Optional[Dict[str, Any]]:
        """Optional falsification test for the strategy's reported alpha.

        Returns a dict describing the null distribution of alpha under a
        "no skill" alternative (e.g. randomly selecting the same number of
        opportunities), or ``None`` when unsupported. Walk-forward calls this
        on the out-of-sample slice so the resulting p-value carries no
        in-sample selection bias for the test statistic itself.
        """
        return None
