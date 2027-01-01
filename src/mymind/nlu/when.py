"""When did it happen? Spoken time phrases become dates (for a memory) or windows of days (for a question),
measured from when you spoke.

The LLM only copies the phrase ("the other day"); the arithmetic happens here, because small models get dates wrong.
Our own table handles the common relative phrases; dateparser handles absolute dates ("December 3rd").
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import date, datetime, timedelta
from typing import Any

ENGLISH = "en"
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
MONTHS = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
)  # fmt: skip
NUMBERS = {
    w: i for i, w in enumerate(("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"), 1)
} | {"a": 1, "an": 1, "a couple of": 2, "a few": 3}
# The first month of each, in the northern hemisphere
SEASONS = {"spring": 3, "summer": 6, "autumn": 9, "fall": 9, "winter": 12}

# Fixed offsets in days from the day you spoke. "The other day" is vague; a few days ago is the best single guess.
_OFFSETS = {
    "today": 0, "this morning": 0, "this afternoon": 0, "this evening": 0, "tonight": 0,
    "yesterday": -1, "last night": -1, "yesterday morning": -1, "yesterday evening": -1,
    "the other day": -3, "last week": -7, "tomorrow": 1,
}  # fmt: skip

# Phrases that name a span rather than a day: only questions use them ("what did I do last month?").
_SPANS = ("recently", "lately", "this week", "this month", "last month", "this year", "last year")
_DAYS = "|".join(WEEKDAYS)
_MONTHS = "|".join(MONTHS)
_SEASONS = "|".join(SEASONS)
_YEAR = r"(?:19|20)\d\d"
_COUNT = r"\d{1,2}|" + "|".join(sorted(NUMBERS, key=len, reverse=True))
# (each is also matched whole, so groups are only counted there)
_AGO = rf"({_COUNT}) (day|week|month|year)s? ago"
_IN_MONTH = rf"(?:in|last|this) ({_MONTHS})(?: ({_YEAR}))?"  # not a bare month: "may" is usually the verb
_SEASON = rf"(last|this|in the) ({_SEASONS})(?! of)"
_DAY = (
    "|".join(sorted((re.escape(p) for p in (*_OFFSETS, *_SPANS)), key=len, reverse=True))
    + rf"|{_AGO}"
    + rf"|(?:last|next|on|this past|this) (?:{_DAYS})"
    + rf"|(?:{_MONTHS}) \d{{1,2}}(?:st|nd|rd|th)?(?!\d)"
    + rf"|{_IN_MONTH}|{_SEASON}"
)
# After "since" or "between", a month, a weekday or a year alone is a time too.
_POINT = rf"{_DAY}|(?:{_MONTHS})(?: {_YEAR})?|(?:{_DAYS})|{_YEAR}"
_STRETCHES = ("since ", "between ")
_PATTERN = re.compile(rf"\b(?:since (?:{_POINT})|between (?:{_POINT}) and (?:{_POINT})|{_DAY})\b", re.IGNORECASE)


def find_when(text: str, language: str = ENGLISH) -> str | None:
    """The first time phrase in `text` that `resolve_when` understands, as spoken. English only: in other languages
    the model copies the phrase (finding it in code would need each language's table)."""
    if language != ENGLISH:
        return None
    m = _PATTERN.search(text)
    return m.group(0) if m else None


def replace_whens(text: str, replacement: Callable[[re.Match[str]], str]) -> str:
    """`text` with each time phrase in it replaced (English only, as `find_when`)."""
    return _PATTERN.sub(replacement, text)


def _weekday(phrase: str, today: date, future: bool) -> date | None:
    m = re.fullmatch(rf"(last|next|on|this past|this)?\s*({_DAYS})", phrase)
    if not m:
        return None
    which, target = m.group(1), WEEKDAYS.index(m.group(2))
    back = (today.weekday() - target) % 7
    ahead = (target - today.weekday()) % 7
    if which == "next":
        return today + timedelta(days=ahead or 7)
    if which in ("last", "this past"):
        return today - timedelta(days=back or 7)
    if which == "this" or future:  # "this Friday", or a plan: the coming one, today included
        return today + timedelta(days=ahead)
    return today - timedelta(days=back)  # "on Wednesday" in a memory: the most recent one, today included


def _day_of_month(phrase: str, today: date, future: bool) -> date | None:
    """ "The 4th": the last one, today included, or for a plan the coming one. In a month without it, its last day."""
    m = re.fullmatch(r"(?:on )?(?:the )?(\d{1,2})(?:st|nd|rd|th)", phrase)
    if not m or not 1 <= int(m.group(1)) <= 31:
        return None

    def in_month(first: date) -> date:
        return min(first + timedelta(days=int(m.group(1)) - 1), _month(first)[1])

    first, last = _month(today)
    day = in_month(first)
    if future and day < today:
        return in_month(last + timedelta(days=1))
    if not future and day > today:
        return in_month(_month(first - timedelta(days=1))[0])
    return day


def resolve_when(
    phrase: str | None, spoken_at: datetime, *, future: bool = False, language: str = ENGLISH
) -> date | None:
    """The date `phrase` refers to, or None if it doesn't name one. `future`: it's a plan, so a bare weekday
    ("on Monday") means the coming one rather than the last one. Other languages than English go to dateparser."""
    if not phrase:
        return None
    if language != ENGLISH:
        return _parsed(phrase, spoken_at, language, future=future)
    p = re.sub(r"\s+", " ", phrase.strip().lower())
    if future:
        p = re.sub(r"^(?:by|before|until) ", "", p)
    today = spoken_at.date()
    if p in _OFFSETS:
        return today + timedelta(days=_OFFSETS[p])
    if ago := _ago(p):
        return _back(today, *ago)
    return _weekday(p, today, future) or _day_of_month(p, today, future) or _absolute(p, spoken_at, future=future)


def _ago(phrase: str) -> tuple[int, str] | None:
    """ "Three weeks ago" as (3, "week")."""
    m = re.fullmatch(_AGO, phrase)
    return (int(m.group(1)) if m.group(1).isdigit() else NUMBERS[m.group(1)], m.group(2)) if m else None


def _back(today: date, n: int, unit: str) -> date:
    if unit in ("day", "week"):
        return today - timedelta(days=n * (7 if unit == "week" else 1))
    months = today.year * 12 + today.month - 1 - n * (12 if unit == "year" else 1)
    first = date(months // 12, months % 12 + 1, 1)
    return min(first + timedelta(days=today.day - 1), _month(first)[1])  # a month ago from the 31st: its last day


def exact_day(phrase: str, spoken_at: datetime, *, future: bool = False) -> date | None:
    """The date `phrase` names, unless it's only roughly then ("the other day", "last week", "three weeks ago")."""
    first, last = when_window(phrase, spoken_at) or (date.min, date.min)
    return resolve_when(phrase, spoken_at, future=future) if last - first <= timedelta(days=2) else None


def _absolute(phrase: str, spoken_at: datetime, *, future: bool = False) -> date | None:
    # dateparser reads too much into words alone ("recently", "banana"), and a day into a stretch of time
    if not re.search(r"\d", phrase) or phrase.startswith(_STRETCHES) or re.fullmatch(_IN_MONTH, phrase):
        return None
    return _parsed(phrase, spoken_at, ENGLISH, future=future)


def _parsed(phrase: str, spoken_at: datetime, language: str, *, future: bool = False) -> date | None:
    """dateparser's reading of a time phrase; failing that, of the date it finds inside it ("am 3. Dezember")."""
    import dateparser  # slow to import: only when needed
    from dateparser.search import search_dates

    settings: Any = {
        "RELATIVE_BASE": spoken_at.replace(tzinfo=None),
        "PREFER_DATES_FROM": "future" if future else "past",
    }
    try:
        found = dateparser.parse(phrase, languages=[language], settings=settings)
        if found is None and language != ENGLISH:
            inside = search_dates(phrase, languages=[language], settings=settings)
            found = inside[0][1] if inside else None
    except ValueError:  # a language dateparser doesn't know
        return None
    return found.date() if found else None


Window = tuple[date, date]  # first and last day, inclusive


def when_window(phrase: str | None, spoken_at: datetime, language: str = ENGLISH) -> Window | None:
    """The days a question's time phrase covers ("the other day" = one to ten days ago), or None. In other
    languages than English, only the day a phrase names."""
    if not phrase:
        return None
    if language != ENGLISH:
        day = resolve_when(phrase, spoken_at, language=language)
        return (day, day) if day else None
    p = re.sub(r"\s+", " ", phrase.strip().lower())
    today = spoken_at.date()
    if (span := _span(p, today)) is not None:
        return span
    if p.startswith(_STRETCHES):
        return _stretch(p, spoken_at)
    if ago := _ago(p):
        return _around(today, *ago)
    day = resolve_when(p, spoken_at)
    return (day, day) if day else None


def _around(today: date, n: int, unit: str) -> Window:
    """The days "three weeks ago" may mean: people round."""
    day = _back(today, n, unit)
    if unit == "year":
        return date(day.year, 1, 1), date(day.year, 12, 31)
    give = timedelta(days={"day": 1, "week": 3, "month": 15}[unit])
    return day - give, min(day + give, today)


def _stretch(p: str, spoken_at: datetime) -> Window | None:
    """ "Since June": until today. "Between May and July": both included."""
    kind, _, rest = p.partition(" ")
    start, _, end = rest.partition(" and ")
    first = _point(start, spoken_at)
    last = _point(end, spoken_at) if kind == "between" else (spoken_at.date(), spoken_at.date())
    if not first or not last:
        return None
    since, until = first[0], last[1]
    if since > until:  # "between November and February": the November before. Or "between Friday and Monday"
        since = _back(since, 1, "week" if since - until <= timedelta(days=7) else "year")
    return (since, until) if since <= until else None


def _point(p: str, spoken_at: datetime) -> Window | None:
    """One end of "since…" or "between…": there a month or a year may stand alone."""
    if re.fullmatch(_YEAR, p):
        return date(int(p), 1, 1), date(int(p), 12, 31)
    if re.fullmatch(rf"(?:{_MONTHS})(?: {_YEAR})?", p):
        p = f"in {p}"
    return when_window(p, spoken_at)


def _span(p: str, today: date) -> Window | None:
    monday = today - timedelta(days=today.weekday())
    first = today.replace(day=1)
    spans: dict[str, Window] = {
        "the other day": (today - timedelta(days=10), today - timedelta(days=1)),
        "recently": (today - timedelta(days=30), today),
        "lately": (today - timedelta(days=30), today),
        "this week": (monday, today),
        "last week": (monday - timedelta(days=7), monday - timedelta(days=1)),
        "this month": (first, today),
        "last month": (_month(first - timedelta(days=1))),
        "this year": (date(today.year, 1, 1), today),
        "last year": (date(today.year - 1, 1, 1), date(today.year - 1, 12, 31)),
    }
    if p in spans:
        return spans[p]
    if m := re.fullmatch(_IN_MONTH, p):  # with no year, the most recent one, this month included
        month = MONTHS.index(m.group(1)) + 1
        year = int(m.group(2) or (today.year if month <= today.month else today.year - 1))
        return _month(date(year, month, 1))
    if re.fullmatch(rf"in {_YEAR}", p):
        return date(int(p[-4:]), 1, 1), date(int(p[-4:]), 12, 31)
    if m := re.fullmatch(_SEASON, p):
        return _season(SEASONS[m.group(2)], today, over=m.group(1) == "last")
    return None


def _season(month: int, today: date, *, over: bool) -> Window:
    """The most recent season starting in `month`, so far; `over`: the most recent that has ended."""
    first = date(today.year, month, 1)
    while first > today or (over and _month(first + timedelta(days=62))[1] >= today):
        first = first.replace(year=first.year - 1)
    return first, min(_month(first + timedelta(days=62))[1], today)


def _month(day: date) -> Window:
    first = day.replace(day=1)
    following = (first + timedelta(days=32)).replace(day=1)
    return first, following - timedelta(days=1)


def is_relative(phrase: str) -> bool:
    """Whether `phrase` means something different depending on when it was said ("yesterday", "last Tuesday"),
    unlike a calendar date ("September 12")."""
    return not re.fullmatch(rf"(?:{_MONTHS}) \d{{1,2}}(?:st|nd|rd|th)?", phrase.strip().lower())
