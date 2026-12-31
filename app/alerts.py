"""Alerts for trading failures: halts, exits that keep failing, missed cycles.

The trading code reports facts to an :class:`AlertMonitor` (a cycle started or
ended, these symbols could not be exited). Reporting only touches memory, so it
can never slow down or break trading. :func:`alert_worker` runs once a minute,
works out what is wrong *now*, and tells the person about changes only: a new
problem, a problem that got wider, a problem that went away. A trading halt or
a missed cycle that lasts is repeated once a day.

Two environment variables turn it on; both hold secrets, so neither is logged:

* ``ALERT_URL``: where messages go (see :func:`build_request`).
* ``ALERT_HEARTBEAT_URL``: pinged while the app is up and alerts can be
  delivered. An outside service (e.g. healthchecks.io) raises the alarm when
  the pings stop, which is the one failure the app cannot report itself.
"""
import json
import logging
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional

from utils.calendar import to_eastern
from utils.datetime_ import is_trading_day

logger = logging.getLogger(__name__)

CHECK_SECONDS = 60
HEARTBEAT_EVERY = timedelta(minutes=5)
# The halt check costs a broker call and a history query.
HALT_CHECK_EVERY = timedelta(minutes=5)
# "Broker unreachable" also blocks entries; only alert when it lasts.
HALT_UNKNOWN_AFTER = timedelta(minutes=15)
# An exit is retried every minute; failing for this long is not a hiccup.
EXIT_FAILING_AFTER = timedelta(minutes=5)
# A scheduled cycle must have started by then, and must not run longer than
# this (a full backtest takes up to 90 minutes).
CYCLE_START_GRACE = timedelta(minutes=15)
CYCLE_MAX_DURATION = timedelta(hours=3)
REMIND_EVERY = timedelta(hours=24)
SEND_TIMEOUT_SECONDS = 10

UNKNOWN_HALT = 'risk check unavailable'
# Prefix of the exit sources that are portfolio rebalances.
REBALANCE = 'rebalance:'


@dataclass(frozen=True)
class Issue:
    """Something wrong right now.

    ``parts`` says what it covers (symbols, kind of halt): the person is told
    again only when a part is added, not when the wording changes.
    """
    key: str
    title: str
    detail: str
    parts: FrozenSet[str]
    resolved: str
    remind: bool = True


@dataclass
class _Told:
    issue: Issue
    parts: FrozenSet[str]
    at: datetime


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _clock(moment: datetime) -> str:
    return to_eastern(moment).strftime('%a %b %d, %H:%M ET')


class AlertMonitor:
    """What is currently wrong, from what the trading code reported.

    ``halt_reason`` returns why new entries are blocked, or None.
    ``next_run`` gives the first scheduled cycle after a moment; None means
    no daily cycle is scheduled.
    """

    def __init__(self, halt_reason: Callable[[], Optional[str]],
                 next_run: Optional[Callable[[datetime], datetime]] = None,
                 now: Callable[[], datetime] = _utc_now) -> None:
        self._halt_reason = halt_reason
        self._next_run = next_run
        self._now = now
        self._lock = threading.Lock()
        self._started = now()
        # source -> {what cannot be exited: failing since}
        self._exits: Dict[str, Dict[str, datetime]] = {}
        self._rebalances: Dict[str, str] = {}
        self._running_since: Optional[datetime] = None
        self._completed_at: Optional[datetime] = None
        self._cycle_error: Optional[str] = None
        self._cycle_open: Optional[Issue] = None
        self._halt: Optional[str] = None
        self._halt_checked: Optional[datetime] = None
        self._halt_unknown_since: Optional[datetime] = None

    # -- reported by the trading code ---------------------------------------

    def cycle_started(self, dry_run: bool = False) -> None:
        """A dry run is not the daily cycle: it neither counts nor alerts."""
        if not dry_run:
            with self._lock:
                self._running_since = self._now()

    def cycle_finished(self, result: Dict[str, Any],
                       dry_run: bool = False) -> None:
        if dry_run:
            return
        summary = result.get('trading_summary') or {}
        error = summary.get('aborted')
        if result.get('status') not in ('success', 'market_closed'):
            error = result.get('error') or 'unknown error'
        with self._lock:
            self._running_since = None
            if result.get('status') != 'market_closed':
                # Nothing ran on a closed day, so it settles nothing either.
                self._completed_at = self._now()
                self._cycle_error = str(error) if error else None

    def exits_attempted(self, source: str, failing: Iterable[str]) -> None:
        """``source`` just tried its exits; ``failing`` did not go through.

        Anything it reported before and does not name now counts as fixed.
        """
        with self._lock:
            before = self._exits.get(source, {})
            self._exits[source] = {
                name: before.get(name, self._now()) for name in failing}

    def rebalance_skipped(self, strategy: str, why: str) -> None:
        with self._lock:
            self._rebalances[strategy] = why

    def rebalance_done(self, strategy: str) -> None:
        with self._lock:
            self._rebalances.pop(strategy, None)

    # -- evaluation ---------------------------------------------------------

    def issues(self) -> List[Issue]:
        """Everything wrong right now."""
        now = self._now()
        self._check_halt(now)
        with self._lock:
            self._cycle_open = self._cycle_issue(now)
            found = [self._halt_issue(), self._exit_issue(now),
                     self._rebalance_issue(), self._cycle_open]
        return [issue for issue in found if issue is not None]

    def _check_halt(self, now: datetime) -> None:
        if self._halt_checked and now - self._halt_checked < HALT_CHECK_EVERY:
            return
        self._halt_checked = now
        try:
            reason = self._halt_reason()
        except Exception as e:  # pylint: disable=broad-exception-caught
            reason = f"{UNKNOWN_HALT} ({e})"
        if reason is None or not reason.startswith(UNKNOWN_HALT):
            self._halt, self._halt_unknown_since = reason, None
            return
        # Not knowing is no proof that an earlier halt ended, so it stays.
        self._halt_unknown_since = self._halt_unknown_since or now
        if (self._halt is None
                and now - self._halt_unknown_since >= HALT_UNKNOWN_AFTER):
            self._halt = reason

    def _halt_issue(self) -> Optional[Issue]:
        if self._halt is None:
            return None
        kind = (UNKNOWN_HALT if self._halt.startswith(UNKNOWN_HALT)
                else self._halt.split(':')[0])
        return Issue(
            'halt', "Trading halted: no new buys",
            f"Reason: {self._halt}. Exits still run.",
            frozenset({kind}), "Trading resumed: new buys are allowed again")

    def _exit_issue(self, now: datetime) -> Optional[Issue]:
        stuck = {name: since for failing in self._exits.values()
                 for name, since in failing.items()
                 if now - since >= EXIT_FAILING_AFTER}
        if not stuck:
            return None
        lines = [f"{name}: failing since {_clock(since)}"
                 for name, since in sorted(stuck.items())]
        return Issue(
            'exits', "Exit keeps failing: " + ', '.join(sorted(stuck)),
            "A sale or stop update is not going through, so a position may be "
            "unprotected. Retries continue during market hours.\n"
            + '\n'.join(lines),
            frozenset(stuck), "Exits are going through again",
            # A rebalance that gave up tries again on its next date only.
            remind=any(failing for source, failing in self._exits.items()
                       if not source.startswith(REBALANCE)))

    def _rebalance_issue(self) -> Optional[Issue]:
        if not self._rebalances:
            return None
        return Issue(
            'rebalance', "Rebalance skipped: " + ', '.join(sorted(self._rebalances)),
            '\n'.join(f"{name}: {why}"
                      for name, why in sorted(self._rebalances.items())),
            frozenset(self._rebalances), "Rebalance completed",
            # The next attempt can be a month away.
            remind=False)

    def _cycle_issue(self, now: datetime) -> Optional[Issue]:
        def issue(kind: str, title: str, detail: str) -> Issue:
            return Issue('cycle', title, detail, frozenset({kind}),
                         "Daily trading cycle completed")

        running = self._running_since
        if running is not None:
            if now - running > CYCLE_MAX_DURATION:
                return issue('stuck', "Trading cycle is stuck",
                             f"It started {_clock(running)} and has not finished.")
            # An earlier problem stays open until this run has succeeded.
            return self._cycle_open
        slot = self._last_slot(now)
        if (slot is not None and now - slot > CYCLE_START_GRACE
                and (self._completed_at is None or self._completed_at < slot)):
            return issue('missed', "Daily trading cycle missed",
                         f"The run due {_clock(slot)} did not start.")
        if self._cycle_error is not None:
            return issue('failed', "Trading cycle failed", self._cycle_error)
        return None

    def _last_slot(self, now: datetime) -> Optional[datetime]:
        """The latest scheduled run on a trading day since the app started."""
        if self._next_run is None:
            return None
        slot = self._next_run(now)
        while slot > self._started:
            if slot <= now and is_trading_day(to_eastern(slot)):
                return slot
            # Runs are 23 to 25 hours apart, depending on clock changes.
            slot = self._next_run(slot - timedelta(hours=26))
        return None


class Notifier:
    """Turns the current issues into messages, each sent once."""

    def __init__(self, send: Callable[[str, str], None], label: str) -> None:
        self._send = send
        self._label = label
        self._told: Dict[str, _Told] = {}

    def update(self, issues: List[Issue], now: datetime) -> bool:
        """Send what changed. False if a message could not be delivered.

        An undelivered message is not marked as sent, so the next call tries
        it again.
        """
        delivered = True
        current = {issue.key: issue for issue in issues}
        for key, issue in current.items():
            told = self._told.get(key)
            widened = told is None or bool(issue.parts - told.parts)
            due = (told is not None and issue.remind
                   and now - told.at >= REMIND_EVERY)
            if not widened and not due:
                continue
            title = issue.title if widened else f"Still: {issue.title}"
            if self.message(title, issue.detail):
                self._told[key] = _Told(issue, issue.parts, now)
            else:
                delivered = False
        for key in list(self._told):
            if key in current:
                continue
            if self.message(self._told[key].issue.resolved, "No action needed."):
                del self._told[key]
            else:
                delivered = False
        return delivered

    def message(self, title: str, body: str) -> bool:
        try:
            self._send(f"[{self._label}] {title}", body)
            return True
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.error("Alert not delivered (%s): %s", _describe(e), title)
            return False


# ---------------------------------------------------------------------------
# Delivery
# ---------------------------------------------------------------------------

def _describe(error: Exception) -> str:
    """What went wrong, without the URL (it is a secret)."""
    if isinstance(error, urllib.error.HTTPError):
        return f"HTTP {error.code}"
    return type(error).__name__


def build_request(url: str, title: str, body: str) -> urllib.request.Request:
    """The POST that shows a message in the service behind ``url``.

    Slack and Discord incoming webhooks get their own format; any other
    address is treated as an ntfy topic: the text as body, the title as header.
    To support another service, add its format here.
    """
    host = urllib.parse.urlsplit(url).hostname or ''
    if host == 'hooks.slack.com':
        return _json_request(url, {'text': f"*{title}*\n{body}"})
    if host in ('discord.com', 'discordapp.com'):
        # Discord rejects messages over 2000 characters.
        return _json_request(url, {'content': f"**{title}**\n{body}"[:2000]})
    return urllib.request.Request(
        url, data=body.encode('utf-8'), method='POST',
        headers={'Title': title.encode('ascii', 'replace').decode()})


def _json_request(url: str, payload: Dict[str, str]) -> urllib.request.Request:
    return urllib.request.Request(
        url, data=json.dumps(payload).encode('utf-8'), method='POST',
        headers={'Content-Type': 'application/json'})


def _open(request: Any) -> None:
    with urllib.request.urlopen(request, timeout=SEND_TIMEOUT_SECONDS):
        pass


class AlertLoop:
    """One check a minute: send what changed, then ping the heartbeat."""

    def __init__(self, monitor: AlertMonitor, alert_url: str,
                 heartbeat_url: str, label: str,
                 now: Callable[[], datetime] = _utc_now) -> None:
        self._monitor = monitor
        self._heartbeat_url = heartbeat_url
        self._now = now
        self._notifier = Notifier(
            lambda title, body: _open(build_request(alert_url, title, body)),
            label) if alert_url else None
        # The first ping waits, so an app that keeps crashing at startup never
        # looks healthy.
        self._last_ping = now()
        self._lock = threading.Lock()

    def announce(self) -> None:
        """Tell the person alerts are on; it doubles as a delivery test."""
        if self._notifier is not None:
            self._notifier.message(
                "Alerts are on", "The trading app just started.")

    def check(self) -> None:
        """One check; never raises, whichever thread asks for it."""
        try:
            with self._lock:
                self._check()
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.error("Alert check failed: %s", e)

    def _check(self) -> None:
        now = self._now()
        delivered = True
        if self._notifier is not None:
            delivered = self._notifier.update(self._monitor.issues(), now)
        # No ping while alerts cannot get out: then the outside service is the
        # only one left that can say so.
        if (self._heartbeat_url and delivered
                and now - self._last_ping >= HEARTBEAT_EVERY):
            self._last_ping = now
            try:
                _open(self._heartbeat_url)
            except Exception as e:  # pylint: disable=broad-exception-caught
                logger.warning("Heartbeat ping failed (%s)", _describe(e))


def alert_worker(loop: AlertLoop) -> None:
    """Run ``loop`` once a minute. Never returns."""
    loop.announce()
    while True:
        time.sleep(CHECK_SECONDS)
        loop.check()
