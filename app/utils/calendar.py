"""Trading calendar utilities."""
from datetime import datetime, timezone
from typing import Optional

from .datetime_ import US_EASTERN, get_session, is_trading_day


def to_eastern(dt: Optional[datetime] = None) -> datetime:
    """Return ``dt`` (default: now) as a timezone-aware US/Eastern datetime.

    Naive datetimes are interpreted as the process's *local* time — the same
    assumption ``datetime.now()`` makes — then converted. The previous
    "naive means UTC" assumption silently shifted the RTH window by the
    host's UTC offset whenever the host was not running in UTC.
    """
    if dt is None:
        dt = datetime.now(timezone.utc)
    return dt.astimezone(US_EASTERN)


def is_regular_trading_hours(dt: Optional[datetime] = None) -> bool:
    """True during the regular session (holiday- and early-close-aware)."""
    now = to_eastern(dt)
    session = get_session(now.date())
    if session is None:
        return False
    return session[0] <= now.time() <= session[1]


def is_session_ended(dt: Optional[datetime] = None) -> bool:
    """True on a trading day after that day's actual close (16:00 or 13:00)."""
    now = to_eastern(dt)
    session = get_session(now.date())
    if session is None:
        return False
    return now.time() > session[1]


class TradingCalendar:
    """Injectable wrapper around the trading-day check."""

    def is_trading_day(self, date: Optional[datetime] = None) -> bool:
        """True if the NYSE has a session on ``date`` (default: today)."""
        return is_trading_day(date)
