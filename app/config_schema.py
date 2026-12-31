"""Declarative settings: one line per config key, used for defaults and loading.

``Config`` declares its attributes with :func:`setting`::

    MAX_POSITIONS: int = setting('trading.max_positions', 10, count)

That single line is the attribute name, the JSON path, the default (used when
the key, or the whole file, is missing) and the validator. ``load_settings``
fills every declared attribute, collects *all* invalid values into one
:class:`ConfigError`, and reports JSON keys nothing reads (usually typos).
"""
import copy
import math
import re
from datetime import date, datetime
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Set, Tuple
from zoneinfo import ZoneInfo

# A validator returns an error message, or None when the value is fine.
Validator = Callable[[Any], Optional[str]]

_MISSING = object()


class ConfigError(ValueError):
    """The configuration is missing or unsafe; the app must not start."""


# ---------------------------------------------------------------------------
# Validators
# ---------------------------------------------------------------------------

def _is_number(value: Any) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def boolean(value: Any) -> Optional[str]:
    return None if isinstance(value, bool) else "must be true or false"


def env_flag(name: str, value: Optional[str]) -> bool:
    """An on/off environment variable; unset or empty is off.

    Anything unrecognised raises: a typo must not pick a side on its own.
    """
    word = (value or '').strip().lower()
    if word in ('true', '1', 'yes'):
        return True
    if word in ('', 'false', '0', 'no'):
        return False
    raise ConfigError(f"{name} = {value!r} must be true or false")


def text(value: Any) -> Optional[str]:
    ok = isinstance(value, str) and value.strip()
    return None if ok else "must be a non-empty string"


def number(value: Any) -> Optional[str]:
    return None if _is_number(value) else "must be a number"


def integer(value: Any) -> Optional[str]:
    return None if _is_int(value) else "must be a whole number"


def non_negative(value: Any) -> Optional[str]:
    return None if _is_number(value) and value >= 0 else "must be a number >= 0"


def positive(value: Any) -> Optional[str]:
    return None if _is_number(value) and value > 0 else "must be a number > 0"


def count(value: Any) -> Optional[str]:
    """A whole number that may be zero."""
    return None if _is_int(value) and value >= 0 else "must be a whole number >= 0"


def positive_count(value: Any) -> Optional[str]:
    return None if _is_int(value) and value > 0 else "must be a whole number > 0"


def fraction(value: Any) -> Optional[str]:
    """A percentage written as a fraction: 0.05 is 5%."""
    ok = _is_number(value) and 0 <= value <= 1
    return None if ok else "must be a fraction between 0 and 1 (0.05 = 5%)"


def positive_fraction(value: Any) -> Optional[str]:
    return ("must be a fraction above 0 and at most 1 (0.05 = 5%)"
            if fraction(value) or value == 0 else None)


def worker_count(value: Any) -> Optional[str]:
    ok = _is_int(value) and (value == -1 or value > 0)
    return None if ok else "must be -1 (all cores) or a whole number > 0"


def clock_time(value: Any) -> Optional[str]:
    match = re.fullmatch(r'\s*(\d{1,2}):(\d{1,2})\s*', value) \
        if isinstance(value, str) else None
    ok = match and int(match[1]) < 24 and int(match[2]) < 60
    return None if ok else "must be a 24-hour time such as '15:55'"


def past_date(value: Any) -> Optional[str]:
    """An ISO date that is not in the future (US/Eastern)."""
    try:
        day = date.fromisoformat(value)
    except (TypeError, ValueError):
        return "must be a date such as '2026-12-30'"
    today = datetime.now(ZoneInfo('America/New_York')).date()
    return None if day <= today else "must not be in the future"


def string_list(value: Any) -> Optional[str]:
    ok = isinstance(value, list) and all(
        isinstance(item, str) and item.strip() for item in value)
    if not ok:
        return "must be a list of names"
    return "lists the same name twice" if len(set(value)) < len(value) else None


def weights(value: Any) -> Optional[str]:
    """``{name: fraction}`` whose fractions do not promise more than 100%."""
    if not isinstance(value, dict):
        return "must be an object of name: weight"
    bad = {name: w for name, w in value.items() if fraction(w)}
    if bad:
        return f"weights must be fractions between 0 and 1, got {bad}"
    total = sum(value.values())
    return (f"weights sum to {total:g}, more than 1" if total > 1 + 1e-9
            else None)


def mapping(value: Any) -> Optional[str]:
    """Any JSON object; its contents are validated by whoever reads it."""
    return None if isinstance(value, dict) else "must be an object"


def optional(validator: Validator) -> Validator:
    """Also accept null, meaning "off"."""
    return lambda value: None if value is None else validator(value)


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

class Setting:
    """One config key. Declared through :func:`setting`."""

    def __init__(self, path: str, default: Any, validator: Validator,
                 convert: Optional[Callable[[Any], Any]] = None) -> None:
        self.path = path
        self.default = default
        self.validator = validator
        self.convert = convert

    def resolve(self, data: Mapping[str, Any]) -> Any:
        """The configured value, or a private copy of the default."""
        value = _lookup(data, self.path)
        return copy.deepcopy(self.default) if value is _MISSING else value

    def paths(self) -> List[str]:
        """The JSON keys this setting reads."""
        return [self.path]


class RangeSetting(Setting):
    """A ``{"start", "stop", "step"}`` object read as a (start, stop, step) tuple.

    Each part falls back to its own default.
    """

    PARTS = ('start', 'stop', 'step')

    def resolve(self, data: Mapping[str, Any]) -> Any:
        parts = (_lookup(data, f"{self.path}.{part}") for part in self.PARTS)
        return tuple(default if part is _MISSING else part
                     for part, default in zip(parts, self.default))

    def paths(self) -> List[str]:
        return [f"{self.path}.{part}" for part in self.PARTS]


def _grid(value: Any) -> Optional[str]:
    start, stop, step = value
    ok = all(map(_is_int, value)) and 0 <= start < stop and step > 0
    return None if ok else (
        "must be whole numbers (start, stop, step) with "
        "0 <= start < stop and step > 0")


def range_setting(path: str, default: Tuple[int, int, int]) -> Any:
    """Declare an optimization grid; see :class:`RangeSetting`."""
    return RangeSetting(path, default, _grid)


def setting(path: str, default: Any, validator: Validator,
            convert: Optional[Callable[[Any], Any]] = None) -> Any:
    """Declare a config key (typed ``Any`` so the attribute keeps its own type)."""
    return Setting(path, default, validator, convert)


def _lookup(data: Mapping[str, Any], path: str) -> Any:
    node: Any = data
    for part in path.split('.'):
        if not isinstance(node, dict) or part not in node:
            return _MISSING
        node = node[part]
    return node


def declared_settings(cls: type) -> Dict[str, Setting]:
    """Every ``setting(...)`` attribute of a class, by attribute name."""
    return {name: value for klass in reversed(cls.__mro__)
            for name, value in vars(klass).items() if isinstance(value, Setting)}


def load_settings(target: Any, data: Any) -> List[str]:
    """Set every declared attribute of ``target`` from ``data``.

    Returns the problems found (empty when the configuration is sound); the
    caller adds its cross-field checks and raises one :class:`ConfigError`.
    """
    if not isinstance(data, dict):
        return ["the top level must be a JSON object"]
    settings = declared_settings(type(target))
    problems = _malformed_sections(data, settings)
    for name, item in settings.items():
        value = item.resolve(data)
        error = item.validator(value)
        if error:
            problems.append(f"{item.path} = {value!r} {error}")
        elif item.convert is not None:
            value = item.convert(value)
        setattr(target, name, value)
    return problems


def _sections(paths: Iterable[str]) -> Set[str]:
    """Every object that has to exist above the given keys."""
    return {'.'.join(parts[:depth])
            for parts in (path.split('.') for path in paths)
            for depth in range(1, len(parts))}


def _known_paths(settings: Mapping[str, Setting]) -> Set[str]:
    return {path for item in settings.values() for path in item.paths()}


def _malformed_sections(data: Mapping[str, Any],
                        settings: Mapping[str, Setting]) -> List[str]:
    """A section that is not an object would silently revert to defaults."""
    return [f"{path} must be an object"
            for path in sorted(_sections(_known_paths(settings)))
            if not isinstance(_lookup(data, path), dict)
            and _lookup(data, path) is not _MISSING]


def unknown_keys(cls: type, data: Mapping[str, Any]) -> List[str]:
    """Dotted paths in ``data`` that no setting reads.

    Keys starting with ``_`` are treated as comments.
    """
    known = _known_paths(declared_settings(cls))
    sections = _sections(known)
    unknown: List[str] = []

    def walk(node: Mapping[str, Any], prefix: str) -> None:
        for key, value in node.items():
            path = f"{prefix}{key}"
            if key.startswith('_') or path in known:
                continue
            if path in sections:
                walk(value, f"{path}.")
            else:
                unknown.append(path)

    walk(data, '')
    return unknown
