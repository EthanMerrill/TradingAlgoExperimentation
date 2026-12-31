"""
Live strategy: monthly ETF rotation (trend following plus dual momentum).

Half the budget follows long trends across asset classes, half holds the three
strongest of them; whatever neither rule invests sits in T-bills. The weights
come from ``quant.policies.rotation_weights``, the same function the research
lab tests (``app/research/strategy_lab.py``, variant ``etf_rotation``).

* Decision: the last session of a month. Trades at the open of the next one.
  The decision date is fixed, so if the first session is missed (outage, data
  not ready) the next two sessions carry out the same plan, and repeating a
  completed plan does nothing.
* Signals are read from the oldest, most liquid fund of each asset class.
  Orders go to a cheaper-per-share fund on the same index, because the engine
  buys whole shares and a small account cannot size an expensive one.
* No stop-loss or take-profit: the backtest had none, the monthly rule is the
  exit.
"""
import logging
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional

import pandas as pd

from quant import policies
from strategies.base import (
    BacktestResult, LiveSignal, RebalancePlan, Strategy, StrategyContext)
from strategies.daily_closes import fetch_daily_closes
from utils.calendar import to_eastern
from utils.datetime_ import get_session

logger = logging.getLogger(__name__)

TREND_ASSETS = ("SPY", "QQQ", "IWM", "EFA", "EEM", "VNQ", "TLT", "IEF", "LQD", "HYG", "GLD", "DBC")
MOMENTUM_ASSETS = ("SPY", "QQQ", "IWM", "EFA", "EEM", "VNQ", "TLT", "GLD", "DBC")
CASH_ASSET = "BIL"

# Signal fund -> fund actually traded. Checked 2026-12-30: daily returns
# correlate 0.95 or more with the signal fund. SCHH was rejected for VNQ because
# it lagged by 1.6% a year.
TRADED_FUND: Dict[str, str] = {
    "SPY": "SPYM", "QQQ": "QQQM", "IWM": "SCHA", "EFA": "SCHF", "EEM": "EEM",
    "VNQ": "XLRE", "TLT": "SPTL", "IEF": "SCHR", "LQD": "SPBO", "HYG": "SPHY",
    "GLD": "GLDM", "DBC": "DBC", "BIL": "BIL",
}
HISTORY_ROWS = 253      # 12-month return needs 252 earlier closes
CATCH_UP_SESSIONS = 3   # sessions of a new month in which the plan may run


def month_sessions_so_far(day: date) -> int:
    """Trading sessions of ``day``'s month up to and including ``day``."""
    return sum(get_session(day.replace(day=d)) is not None for d in range(1, day.day + 1))


def last_session_of_previous_month(day: date) -> date:
    """The decision date of the plan carried out in ``day``'s month."""
    current = day.replace(day=1) - timedelta(days=1)
    while get_session(current) is None:
        current -= timedelta(days=1)
    return current


class ETFRotationStrategy(Strategy):
    """Monthly asset-class rotation with T-bills as the resting place."""

    name = "etf_rotation"
    execution_style = "portfolio"

    def backtest(self, data: pd.DataFrame, symbol: str, initial_cash: float = 10000,
                 prepared: Any = None, **params: Any) -> BacktestResult:
        """Not defined per symbol: the rule weighs assets against each other."""
        return BacktestResult(symbol=symbol, profitable=False, strategy_name=self.name)

    def is_rebalance_due(self, as_of: Any) -> bool:
        """True on the first ``CATCH_UP_SESSIONS`` sessions of a month."""
        today = to_eastern(as_of).date()
        return (get_session(today) is not None
                and month_sessions_so_far(today) <= CATCH_UP_SESSIONS)

    def target_weights(self, close: pd.DataFrame) -> pd.Series:
        """Traded fund -> share of the budget, from signal-fund closes."""
        weights = policies.park_cash(
            policies.rotation_weights(close, TREND_ASSETS, MOMENTUM_ASSETS), CASH_ASSET)
        return weights[weights > 1e-6].rename(index=TRADED_FUND)

    def _signal_closes(self, data_provider: Any, decision_day: date) -> Optional[pd.DataFrame]:
        """Closes through ``decision_day``; None if anything is missing."""
        end = datetime.combine(decision_day, datetime.min.time()) + timedelta(hours=23)
        symbols = sorted(set(TREND_ASSETS) | set(MOMENTUM_ASSETS))
        close = fetch_daily_closes(data_provider, symbols, end - timedelta(days=HISTORY_ROWS * 1.6),
                                   end, owner=self.name)
        if not close.empty:
            close = close[close.index.date <= decision_day].tail(HISTORY_ROWS)
        absent = [s for s in symbols if s not in close]
        if absent or len(close) < HISTORY_ROWS or close.index[-1].date() != decision_day \
                or close.iloc[-1].isna().any():
            logger.error("etf_rotation: incomplete closes for %s (missing %s, %d rows) -- "
                         "no rebalance", decision_day, absent, len(close))
            return None
        # A gap inside the window would silently drop an asset from a rule.
        return close.ffill()

    def rebalance_plan(self, ctx: StrategyContext) -> Optional[RebalancePlan]:
        decision_day = last_session_of_previous_month(to_eastern(ctx.as_of).date())
        close = self._signal_closes(ctx.data_provider, decision_day)
        if close is None:
            return None
        weights = self.target_weights(close)
        held: List[str] = [p.symbol for p in (ctx.positions_manager.positions or [])
                           if not p.closed and p.strategy_name == self.name]
        exits = [(s, "rotation_exit") for s in held if s not in weights.index]
        signal_fund = {traded: source for source, traded in TRADED_FUND.items()}
        entries = [
            # Price is only a fallback: the engine quotes the traded fund.
            LiveSignal(symbol=s, strategy_name=self.name, composite_score=float(w),
                       extra={"weight": float(w), "rank": i + 1, "signal": signal_fund[s]})
            for i, (s, w) in enumerate(weights.sort_values(ascending=False).items())
            if s not in held]
        notes = {"decision_close": str(decision_day),
                 "weights": {s: round(float(w), 3) for s, w in weights.items()}}
        logger.info("etf_rotation plan: exits=%s entries=%s notes=%s",
                    [s for s, _ in exits], [e.symbol for e in entries], notes)
        return RebalancePlan(
            strategy_name=self.name, exits=exits, entries=entries, slots=len(weights),
            min_cash_pct=0.0, notes=notes,
            targets={s: float(weights[s]) for s in held if s in weights.index})
