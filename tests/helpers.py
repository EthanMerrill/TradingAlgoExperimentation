"""Shared test helpers (importable because pytest puts tests/ on sys.path)."""
import contextlib
import os
import time


@contextlib.contextmanager
def process_timezone(name: str):
    """Run a block as if the host's local timezone were ``name``.

    Naive datetimes mean "process-local time" in this codebase, so any test
    that passes one must pin the zone instead of inheriting the machine's.
    Use canonical names (``America/New_York``): the C library silently falls
    back to UTC for aliases such as ``US/Eastern`` that a host may not ship.
    """
    previous = os.environ.get('TZ')
    os.environ['TZ'] = name
    time.tzset()
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop('TZ', None)
        else:
            os.environ['TZ'] = previous
        time.tzset()


def pin_timezone(testcase, name: str) -> None:
    """``process_timezone`` for the rest of a unittest ``testcase``."""
    zone = process_timezone(name)
    zone.__enter__()
    testcase.addCleanup(zone.__exit__, None, None, None)
