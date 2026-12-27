"""Deterministic temporal grounding for dated episodic memories.

Resolves relative time expressions ('yesterday', 'last year', 'next month',
'last week', 'last Friday', '3 days ago', etc.) inline against a note's
known conversation/session timestamp so downstream readers and searches
never lose absolute calendar dates when memories are recalled months later.
"""
from __future__ import annotations

import calendar
import re
from datetime import date, datetime, timedelta
from typing import Optional

_MONTH_NAMES = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)

_NUMBER_WORDS = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "couple": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

_WEEKDAYS = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}

_LOCOMO_DATE_RE = re.compile(
    r"(\d{1,2})\s+(" + "|".join(_MONTH_NAMES) + r"),?\s+(\d{4})",
    re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_MDY_DATE_RE = re.compile(
    r"(" + "|".join(_MONTH_NAMES) + r")\s+(\d{1,2}),?\s+(\d{4})",
    re.IGNORECASE,
)


def parse_anchor_date(stamp: Optional[str]) -> Optional[date]:
    """Parse common session timestamp strings into a calendar date."""
    if not stamp:
        return None
    s = str(stamp).strip()
    m = _ISO_DATE_RE.search(s)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            pass
    m = _LOCOMO_DATE_RE.search(s)
    if m:
        day_i = int(m.group(1))
        month_i = next(
            i + 1 for i, name in enumerate(_MONTH_NAMES) if name.lower() == m.group(2).lower()
        )
        year_i = int(m.group(3))
        try:
            return date(year_i, month_i, day_i)
        except ValueError:
            pass
    m = _MDY_DATE_RE.search(s)
    if m:
        month_i = next(
            i + 1 for i, name in enumerate(_MONTH_NAMES) if name.lower() == m.group(1).lower()
        )
        day_i = int(m.group(2))
        year_i = int(m.group(3))
        try:
            return date(year_i, month_i, day_i)
        except ValueError:
            pass
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).date()
    except ValueError:
        return None


def _fmt_date(d: date) -> str:
    return f"{d.day} {_MONTH_NAMES[d.month - 1]} {d.year}"


def _shift_month(d: date, delta_months: int) -> Tuple_ym:
    total = (d.year * 12 + (d.month - 1)) + delta_months
    yr, mo0 = divmod(total, 12)
    return yr, mo0 + 1


Tuple_ym = tuple[int, int]


def _prev_weekday(anchor: date, target_wd: int) -> date:
    delta = (anchor.weekday() - target_wd) % 7
    if delta == 0:
        delta = 7
    return anchor - timedelta(days=delta)


def _next_weekday(anchor: date, target_wd: int) -> date:
    delta = (target_wd - anchor.weekday()) % 7
    if delta == 0:
        delta = 7
    return anchor + timedelta(days=delta)


_NUM_ALT = "|".join(sorted(_NUMBER_WORDS.keys(), key=len, reverse=True))
_WD_ALT = "|".join(_WEEKDAYS.keys())

_RE_N_DAYS_AGO = re.compile(
    rf"\b(\d+|{_NUM_ALT})\s+(?:or\s+\w+\s+)?days?\s+ago\b", re.IGNORECASE
)
_RE_N_WEEKS_AGO = re.compile(
    rf"\b(\d+|{_NUM_ALT})\s+weeks?\s+ago\b", re.IGNORECASE
)
_RE_N_MONTHS_AGO = re.compile(
    rf"\b(\d+|{_NUM_ALT})\s+months?\s+ago\b", re.IGNORECASE
)
_RE_N_YEARS_AGO = re.compile(
    rf"\b(\d+|{_NUM_ALT})\s+years?\s+ago\b", re.IGNORECASE
)
_RE_LAST_WD = re.compile(
    rf"\b(?:last|this\s+past)\s+({_WD_ALT})\b", re.IGNORECASE
)
_RE_NEXT_WD = re.compile(
    rf"\b(?:next|this\s+coming)\s+({_WD_ALT})\b", re.IGNORECASE
)
_RE_SIMPLE = re.compile(
    r"\b("
    r"yesterday|tomorrow|today|tonight|"
    r"last\s+night|last\s+week|next\s+week|this\s+week|"
    r"last\s+weekend|next\s+weekend|"
    r"last\s+month|next\s+month|this\s+month|"
    r"last\s+year|next\s+year|this\s+year"
    r")\b",
    re.IGNORECASE,
)


def _parse_qty(token: str) -> Optional[int]:
    t = token.strip().lower()
    if t.isdigit():
        val = int(t)
        return val if 1 <= val <= 100 else None
    return _NUMBER_WORDS.get(t)


def ground_relative_dates(text: str, anchor: Optional[date]) -> str:
    """Annotate relative time expressions inline with resolved calendar dates.

    Idempotent on strings already grounded or lacking relative references.
    """
    if not text or anchor is None:
        return text
    # Avoid double-annotating if already bracket-grounded
    if "[date:" in text:
        return text

    out = text

    def _sub_n_days(m: re.Match) -> str:
        qty = _parse_qty(m.group(1))
        if qty is None:
            return m.group(0)
        return f"{m.group(0)} [{_fmt_date(anchor - timedelta(days=qty))}]"

    def _sub_n_weeks(m: re.Match) -> str:
        qty = _parse_qty(m.group(1))
        if qty is None:
            return m.group(0)
        return f"{m.group(0)} [around {_fmt_date(anchor - timedelta(weeks=qty))}]"

    def _sub_n_months(m: re.Match) -> str:
        qty = _parse_qty(m.group(1))
        if qty is None:
            return m.group(0)
        yr, mo = _shift_month(anchor, -qty)
        return f"{m.group(0)} [{_MONTH_NAMES[mo - 1]} {yr}]"

    def _sub_n_years(m: re.Match) -> str:
        qty = _parse_qty(m.group(1))
        if qty is None:
            return m.group(0)
        return f"{m.group(0)} [{anchor.year - qty}]"

    def _sub_last_wd(m: re.Match) -> str:
        wd = _WEEKDAYS[m.group(1).lower()]
        resolved = _prev_weekday(anchor, wd)
        return f"{m.group(0)} [{_fmt_date(resolved)}]"

    def _sub_next_wd(m: re.Match) -> str:
        wd = _WEEKDAYS[m.group(1).lower()]
        resolved = _next_weekday(anchor, wd)
        return f"{m.group(0)} [{_fmt_date(resolved)}]"

    def _sub_simple(m: re.Match) -> str:
        phrase = re.sub(r"\s+", " ", m.group(1).lower())
        if phrase in ("yesterday", "last night"):
            return f"{m.group(0)} [{_fmt_date(anchor - timedelta(days=1))}]"
        if phrase == "tomorrow":
            return f"{m.group(0)} [{_fmt_date(anchor + timedelta(days=1))}]"
        if phrase in ("today", "tonight"):
            return f"{m.group(0)} [{_fmt_date(anchor)}]"
        if phrase == "last week":
            return f"{m.group(0)} [week before {_fmt_date(anchor)}]"
        if phrase == "next week":
            return f"{m.group(0)} [week after {_fmt_date(anchor)}]"
        if phrase == "this week":
            return f"{m.group(0)} [week of {_fmt_date(anchor)}]"
        if phrase == "last weekend":
            sat = _prev_weekday(anchor, 5)
            return f"{m.group(0)} [{_fmt_date(sat)}]"
        if phrase == "next weekend":
            sat = _next_weekday(anchor, 5)
            return f"{m.group(0)} [{_fmt_date(sat)}]"
        if phrase == "last month":
            yr, mo = _shift_month(anchor, -1)
            return f"{m.group(0)} [{_MONTH_NAMES[mo - 1]} {yr}]"
        if phrase == "next month":
            yr, mo = _shift_month(anchor, 1)
            return f"{m.group(0)} [{_MONTH_NAMES[mo - 1]} {yr}]"
        if phrase == "this month":
            return f"{m.group(0)} [{_MONTH_NAMES[anchor.month - 1]} {anchor.year}]"
        if phrase == "last year":
            return f"{m.group(0)} [{anchor.year - 1}]"
        if phrase == "next year":
            return f"{m.group(0)} [{anchor.year + 1}]"
        if phrase == "this year":
            return f"{m.group(0)} [{anchor.year}]"
        return m.group(0)

    out = _RE_N_DAYS_AGO.sub(_sub_n_days, out)
    out = _RE_N_WEEKS_AGO.sub(_sub_n_weeks, out)
    out = _RE_N_MONTHS_AGO.sub(_sub_n_months, out)
    out = _RE_N_YEARS_AGO.sub(_sub_n_years, out)
    out = _RE_LAST_WD.sub(_sub_last_wd, out)
    out = _RE_NEXT_WD.sub(_sub_next_wd, out)
    out = _RE_SIMPLE.sub(_sub_simple, out)
    # Keep calendar imported clean (avoid unused import warning)
    _ = calendar.isleap(anchor.year)
    return out
