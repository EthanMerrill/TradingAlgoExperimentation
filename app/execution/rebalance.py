"""Carrying out a ``portfolio`` strategy's RebalancePlan.

``plan_resizes`` and ``entry_notional`` are the pure decisions.
``RebalanceExecutor`` runs them in an order that keeps the account honest:

1. sell ``plan.exits``;
2. trim holdings that are above their target weight;
3. wait (bounded) for the sale proceeds to show up in the account's cash;
4. add to holdings below their target, then buy ``plan.entries``.

Every step starts from the broker's current positions and cash, so running the
same plan again after a partial failure only does what is still missing.
"""
import logging
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from positions import PositionsFetchError
from utils import utc_now

logger = logging.getLogger(__name__)

DEFAULT_BAND_PCT = 0.20
DEFAULT_CASH_WAIT_SECONDS = 20.0
_CASH_POLL_SECONDS = 1.0
# Fees make the cash received a little less than price x quantity.
_PROCEEDS_TOLERANCE = 0.99


@dataclass(frozen=True)
class Resize:
    """Whole-share change for one holding (negative = sell)."""
    position: Any
    shares: int
    price: float


def _number(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def plan_resizes(holdings: List[Any], targets: Mapping, budget: float,
                 band_pct: float) -> List[Resize]:
    """Trades that bring drifted holdings back to ``targets``.

    ``targets`` maps symbol -> fraction of ``budget``. A holding is left alone
    while its value is within ``band_pct`` of the target value (0.2 = 20%), or
    when it has no target. A target of 0 sells everything.
    """
    resizes = []
    for pos in holdings:
        weight = _number(targets.get(pos.symbol))
        price = _number(getattr(pos, 'current_price', None))
        if weight is None or weight < 0 or not price or price <= 0 \
                or pos.quantity <= 0:
            continue
        target = budget * weight
        if weight == 0:
            resizes.append(Resize(pos, -math.ceil(pos.quantity), price))
            continue
        drift = target - pos.quantity * price
        shares = int(drift / price)
        if abs(drift) > band_pct * target and shares != 0:
            resizes.append(Resize(pos, shares, price))
    return resizes


def entry_notional(plan: Any, signal: Any, targets: Mapping,
                   budget: float) -> float:
    """Target notional for a new holding.

    ``signal.extra['weight']`` (or the symbol's entry in ``targets``) is a
    fraction of the strategy budget. Without one, the investable part of the
    budget is split equally over the plan's slots. Unusable weights give 0.
    """
    weight = (signal.extra or {}).get('weight')
    if weight is None:
        weight = targets.get(signal.symbol)
    if weight is None:
        return budget * (1.0 - plan.min_cash_pct) / max(plan.slots, 1)
    number = _number(weight)
    return budget * number if number and number > 0 else 0.0


class RebalanceExecutor:
    """Runs one RebalancePlan through the trading engine."""
    # pylint: disable=protected-access

    def __init__(self, engine: Any, config: Any,
                 get_account: Callable[[], Optional[Dict[str, Any]]]):
        self._engine = engine
        self._config = config
        self._get_account = get_account

    def run(self, plan: Any) -> Dict[str, Any]:
        """Execute ``plan``; the summary's ``errors`` tell what to retry."""
        engine, name = self._engine, plan.strategy_name
        summary: Dict[str, Any] = {
            'timestamp': utc_now(), 'strategy': name, 'new_positions': 0,
            'orders_placed': 0, 'positions_exited': 0, 'positions_resized': 0,
            'errors': [], 'dry_run': engine.dry_run, 'orders': [],
        }
        mine = self._load_holdings(name, summary)
        if mine is None:
            return summary
        targets = getattr(plan, 'targets', None)
        targets = targets if isinstance(targets, Mapping) else {}

        cash_before = self._account()[1]
        proceeds = self._sell_exits(plan, mine, summary)
        equity = self._account()[0]
        if equity <= 0:
            summary['errors'].append("account equity unavailable")
            return summary
        budget = engine._strategy_budgets(equity).get(name, 0.0)
        exposure = engine._exposure_multiplier()

        if targets:
            # Selling because the drawdown could not be measured would be
            # wrong, so an unknown multiplier does not shrink the targets.
            known = engine._exposure_is_known()
            proceeds += self._trim(
                name, [p for p in mine if not p.closed], targets,
                budget * (exposure if known else 1.0), summary)
        cash_ready = self._await_cash(cash_before, proceeds)
        if targets:
            mine = self._load_holdings(name, summary)
            if mine is None:
                return summary

        equity, cash = self._account()
        if equity <= 0:
            summary['errors'].append("account equity unavailable")
            return summary
        self._buy(plan, targets, budget, exposure,
                  self._investable(equity, cash),
                  cash_ready and not engine.has_unfilled_sales(), summary)

        if summary['positions_resized'] and not engine.dry_run:
            self._load_holdings(name, summary)   # persist the new quantities
        if not engine.dry_run:
            engine._positions_manager.persist_positions()
        logger.info("🔁 %s rebalance done: %s", name, {
            k: summary[k] for k in ('positions_exited', 'positions_resized',
                                    'new_positions', 'errors')})
        return summary

    # -- account and holdings ------------------------------------------------

    def _load_holdings(self, name: str,
                       summary: Dict[str, Any]) -> Optional[List[Any]]:
        try:
            positions = self._engine._positions_manager \
                .get_and_reconcile_positions()
        except PositionsFetchError as e:
            summary['errors'].append(f"positions unavailable: {e}")
            logger.error("Rebalance %s stopped — broker positions "
                         "unavailable: %s", name, e)
            return None
        return [p for p in (positions or []) if not p.closed
                and getattr(p, 'strategy_name', None) == name]

    def _account(self) -> Tuple[float, Optional[float]]:
        """(equity or 0, cash or None)."""
        account = self._get_account() or {}
        return (_number(account.get('equity')) or 0.0,
                _number(account.get('cash')))

    def _setting(self, name: str, default: float) -> float:
        value = getattr(self._config, name, default)
        return float(value) if isinstance(value, (int, float)) else default

    def _investable(self, equity: float, cash: Optional[float]) -> float:
        """Cash above the account-wide reserve."""
        reserve = equity * (getattr(self._config, 'MIN_CASH_PCT', 0.0) or 0.0)
        return max(0.0, (cash or 0.0) - reserve)

    def _await_cash(self, before: Optional[float], proceeds: float) -> bool:
        """Wait until confirmed sale proceeds are in the account's cash.

        Returns False if they are not there in time; the caller then has only
        the cash the broker reports.
        """
        if proceeds <= 0:
            return True
        expected = None if before is None else (
            before + proceeds * _PROCEEDS_TOLERANCE)
        deadline = time.monotonic() + self._setting(
            'REBALANCE_CASH_WAIT_SECONDS', DEFAULT_CASH_WAIT_SECONDS)
        while expected is not None:
            cash = self._account()[1]
            if cash is not None and cash >= expected:
                return True
            if time.monotonic() >= deadline:
                break
            time.sleep(_CASH_POLL_SECONDS)
        logger.warning("Sale proceeds of $%.2f are not in the account's cash "
                       "yet", proceeds)
        return False

    # -- sells ---------------------------------------------------------------

    def _sell_exits(self, plan: Any, mine: List[Any],
                    summary: Dict[str, Any]) -> float:
        """Sell the plan's exits; return the confirmed proceeds."""
        proceeds = 0.0
        for symbol, reason in plan.exits:
            pos = next((p for p in mine if p.symbol == symbol), None)
            if pos is not None:
                proceeds += self._exit(plan.strategy_name, pos, reason, summary)
        return proceeds

    def _exit(self, name: str, pos: Any, reason: str,
              summary: Dict[str, Any]) -> float:
        quantity = abs(pos.quantity)
        if not self._engine._force_close_position(summary, pos, reason):
            summary['errors'].append(f"{pos.symbol}: exit failed ({reason})")
            return 0.0
        logger.info("🔁 %s: sold %s (%s)", name, pos.symbol, reason)
        if self._engine.dry_run or getattr(pos, 'exit_price_estimated', False):
            return 0.0       # no confirmed fill: don't count on the cash
        return quantity * (_number(getattr(pos, 'exit_price', None)) or 0.0)

    def _trim(self, name: str, mine: List[Any], targets: Mapping,
              budget: float, summary: Dict[str, Any]) -> float:
        """Sell the excess of overweight holdings; return the proceeds."""
        proceeds = 0.0
        band = self._setting('REBALANCE_BAND_PCT', DEFAULT_BAND_PCT)
        for resize in plan_resizes(mine, targets, budget, band):
            pos, shares = resize.position, -resize.shares
            if shares <= 0:
                continue
            if not self._can_resize(pos.symbol, summary):
                continue
            if shares >= pos.quantity:
                proceeds += self._exit(name, pos, "target_weight_zero", summary)
                continue
            received = self._engine.trim_position(pos, shares, "target_weight")
            if received is None:
                summary['errors'].append(
                    f"{pos.symbol}: exit failed (trim of {shares} shares)")
                continue
            proceeds += received
            self._record_resize(summary, name, pos.symbol, 'SELL', shares)
        return proceeds

    def _can_resize(self, symbol: str, summary: Dict[str, Any]) -> bool:
        """An order still working on the symbol makes its size unknown."""
        if self._engine.has_working_order(symbol):
            summary['errors'].append(
                f"{symbol}: resize unavailable (another order is working)")
            return False
        return True

    def _record_resize(self, summary: Dict[str, Any], name: str, symbol: str,
                       action: str, shares: int) -> None:
        summary['positions_resized'] += 1
        summary['orders_placed'] += 1
        self._engine._record_order(
            summary, symbol=symbol, action=action, shares=shares,
            order_type='resize', strategy=name, reason='target_weight')

    # -- buys ----------------------------------------------------------------

    def _buy(self, plan: Any, targets: Mapping, budget: float, exposure: float,
             investable: float, cash_ready: bool,
             summary: Dict[str, Any]) -> None:
        """Add to underweight holdings, then open the plan's entries."""
        engine, name = self._engine, plan.strategy_name
        open_now = [p for p in engine._positions_manager.positions
                    if not p.closed]
        mine = [p for p in open_now
                if getattr(p, 'strategy_name', None) == name]
        # An unsettled entry may still fill: keep its slot and its cash.
        unsettled = engine.unsettled_entry_notionals(name)
        investable -= sum(unsettled.values())
        if targets:
            used = sum(p.quantity * (_number(p.current_price) or p.entry_price)
                       for p in mine)
        else:
            used = engine._strategy_notional_used().get(name, 0.0)
        room = budget - used - sum(unsettled.values())

        def reserve_if_unsettled(symbol: str) -> None:
            """A failed buy that may still fill keeps its cash and slot too."""
            nonlocal investable, room
            notional = engine.unsettled_entry_notionals(name).get(symbol)
            if notional is not None and symbol not in unsettled:
                unsettled[symbol] = notional
                investable -= notional
                room -= notional

        def afford(target: float) -> Optional[float]:
            """Notional to buy now; None = wait for cash still on its way."""
            wanted = min(target, room)
            if investable < wanted and not cash_ready:
                return None
            return min(wanted, investable)

        band = self._setting('REBALANCE_BAND_PCT', DEFAULT_BAND_PCT)
        for resize in plan_resizes(mine, targets, budget * exposure, band):
            pos = resize.position
            if resize.shares <= 0 or not self._can_resize(pos.symbol, summary):
                continue
            value = afford(resize.shares * resize.price)
            if value is None:
                summary['errors'].append(
                    f"{pos.symbol}: entry failed (waiting for sale proceeds)")
                continue
            shares = int(value // resize.price)
            if shares < 1:
                continue
            if engine.buy_for_rebalance(name, pos.symbol, shares, resize.price,
                                        add_to_existing=True):
                room -= shares * resize.price
                investable -= shares * resize.price
                self._record_resize(summary, name, pos.symbol, 'BUY', shares)
            else:
                reserve_if_unsettled(pos.symbol)
                summary['errors'].append(
                    f"{pos.symbol}: entry failed ({engine._last_order_error})")

        held = {p.symbol for p in open_now}
        slots_used = len({p.symbol for p in mine} | set(unsettled))
        logger.info(
            "🔁 %s rebalance: budget $%.2f, free $%.2f, cash $%.2f, %d/%d held, "
            "exposure %.2f", name, budget, room, investable, slots_used,
            plan.slots, exposure)
        for sig in plan.entries:
            if slots_used >= plan.slots:
                break
            if sig.symbol in held:
                continue
            if sig.symbol in unsettled:
                summary['errors'].append(
                    f"{sig.symbol}: entry failed (earlier order unsettled)")
                continue
            target = entry_notional(plan, sig, targets, budget) * exposure
            price = self._price(sig)
            if target <= 0 or price <= 0:
                logger.warning("🔁 %s: skipping %s (target $%.2f, price $%.2f)",
                               name, sig.symbol, target, price)
                continue
            value = afford(target)
            if value is None:
                summary['errors'].append(
                    f"{sig.symbol}: entry failed (waiting for sale proceeds)")
                break
            shares = int(value // price)
            if shares < 1:
                logger.info("🔁 %s: no room for %s (value $%.2f, price $%.2f)",
                            name, sig.symbol, value, price)
                if value < target:
                    break        # money has run out, not a pricey share
                continue
            if engine.buy_for_rebalance(
                    name, sig.symbol, shares, price,
                    score=_number(getattr(sig, 'composite_score', 0)) or 0.0):
                slots_used += 1
                held.add(sig.symbol)
                room -= shares * price
                investable -= shares * price
                summary['new_positions'] += 1
                summary['orders_placed'] += 1
                engine._record_order(
                    summary, symbol=sig.symbol, action='BUY', shares=shares,
                    order_type='market', strategy=name,
                    reason=f"rank_{(sig.extra or {}).get('rank', '?')}")
            else:
                reserve_if_unsettled(sig.symbol)
                slots_used += sig.symbol in unsettled
                summary['errors'].append(
                    f"{sig.symbol}: entry failed ({engine._last_order_error})")

    def _price(self, signal: Any) -> float:
        try:
            price = self._engine._get_current_price(signal.symbol)
        except Exception:  # pylint: disable=broad-exception-caught
            price = None
        return _number(price or signal.entry_price) or 0.0
