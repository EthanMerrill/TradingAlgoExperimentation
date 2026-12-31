"""Synthetic inputs shared by the evaluation tests (made-up numbers)."""
import json
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd

RSI, MOM = "rsi_mean_reversion", "momentum_rank"


def trade_row(ret, day, strategy=RSI, **changes):
    """A ``closed_trades`` row with a confirmed exit."""
    side = changes.get("side", "long")
    sign = -1 if side == "short" else 1
    row = {
        "symbol": "TEST", "side": side, "quantity": 10.0, "entry_price": 100.0,
        "exit_price": 100.0 * (1 + sign * ret),
        "exit_date": datetime(day.year, day.month, day.day, 15,
                              tzinfo=timezone.utc),
        "realized_return": ret, "exit_price_estimated": False,
        "strategy_name": strategy}
    return {**row, **changes}


def trade_history(mean, n=60, strategy=RSI, end=date(2026, 6, 26), std=0.03):
    """``n`` trades, two a week, ending at ``end``, with an exact sample mean."""
    noise = np.random.default_rng(0).normal(0, std, n)
    noise += mean - noise.mean()
    return [trade_row(float(r), end - timedelta(weeks=i // 2), strategy)
            for i, r in enumerate(noise)]


def snapshot_row(day, total_pnl, strategy=RSI, budget=10_000.0, realized=0.0):
    return {"snapshot_date": day.isoformat(), "strategy_name": strategy,
            "realized_pnl": realized, "unrealized_pnl": total_pnl - realized,
            "budget_notional": budget}


def write_expectations(path, **strategies):
    entry = {"win_rate": 0.6, "mean_return": 0.01, "std_return": 0.03,
             "max_drawdown": 0.2, "source": "synthetic test fixture"}
    path.write_text(json.dumps({"version": 1, "strategies": {
        name: {**entry, **(changes or {})}
        for name, changes in strategies.items()}}))
    return str(path)


def make_config(path="missing.json", **evaluation):
    return SimpleNamespace(
        STRATEGIES_ENABLED=[RSI, MOM],
        STRATEGY_ALLOCATION={RSI: 0.75, MOM: 0.25},
        EVALUATION={"expectations_path": path, "history_path": "missing.csv", **evaluation})


class FakeStorage:
    """In-memory stand-in that keeps the first write of a week, like Postgres."""

    def __init__(self, trades=(), snapshots=()):
        self.trades, self.snapshots = list(trades), list(snapshots)
        self.rows = {}

    def load_closed_trades(self, limit=500):
        return self.trades[:limit]

    def load_strategy_performance(self, strategy_name=None):
        return self.snapshots

    def get_latest_positions_df(self, openPosition=True):
        return pd.DataFrame([{"strategy_name": RSI, "entry_price": 100.0,
                              "current_price": 90.0, "side": "long"}])

    def save_strategy_evaluations(self, rows):
        for row in rows:
            self.rows.setdefault((row["iso_week"], row["strategy_name"]), row)
        return True

    def load_strategy_evaluations(self, weeks=1):
        keep = sorted({week for week, _ in self.rows}, reverse=True)[:weeks]
        return [row for (week, _), row in sorted(self.rows.items(), reverse=True)
                if week in keep]
