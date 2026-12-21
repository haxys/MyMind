"""When did it happen? Spoken time phrases become dates (for a memory) or windows of days (for a question),
measured from when you spoke.

The LLM only copies the phrase ("the other day"); the arithmetic happens here, because small models get dates wrong.
Our own table handles the common relative phrases; dateparser handles absolute dates ("December 3rd").
"""

from __future__ import annotations

import re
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
}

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
_COUNT = r"\d{1,2}|" + "|".join(NUMBERS)
_PATTERN = re.compile(
    r"\b(?:"
    + "|".join(sorted((re.escape(p) for p in (*_OFFSETS, *_SPANS)), key=len, reverse=True))
    + rf"|(?:{_COUNT}) days? ago"
    + rf"|(?:last|next|on|this past|this) (?:{_DAYS})"
    + rf"|(?:{_MONTHS}) \d{{1,2}}(?:st|nd|rd|th)?"
    + rf"|(?:in|last|this) (?:{_MONTHS})"  # not a bare month: "may" is usually the verb
    + r")\b",
    re.IGNORECASE,
)


def find_when(text: str, language: str = ENGLISH) -> str | None:
    """The first time phrase in `text` that `resolve_when` understands, as spoken. English only: in other languages
    the model copies the phrase (finding it in code would need each language's table)."""
    if language != ENGLISH:
        return None
    m = _PATTERN.search(text)
    return m.group(0) if m else None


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
    today = spoken_at.date()
    if p in _OFFSETS:
        return today + timedelta(days=_OFFSETS[p])
    if m := re.fullmatch(rf"({_COUNT}) days? ago", p):
        n = int(m.group(1)) if m.group(1).isdigit() else NUMBERS[m.group(1)]
        return today - timedelta(days=n)
    if (day := _weekday(p, today, future)) is not None:
        return day
    return _absolute(p, spoken_at)


def _absolute(phrase: str, spoken_at: datetime) -> date | None:
    if not re.search(r"\d", phrase):  # dateparser reads too much into words alone ("recently", "banana")
        return None
    return _parsed(phrase, spoken_at, ENGLISH)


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
    if m := re.fullmatch(rf"({_COUNT}) days? ago", p):  # people round: give or take a day
        n = int(m.group(1)) if m.group(1).isdigit() else NUMBERS[m.group(1)]
        return today - timedelta(days=n + 1), today - timedelta(days=n - 1)
    day = resolve_when(p, spoken_at)
    return (day, day) if day else None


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
    if m := re.fullmatch(rf"(?:in|last|this) ({_MONTHS})", p):  # the most recent one, this month included
        month = MONTHS.index(m.group(1)) + 1
        year = today.year if month <= today.month else today.year - 1
        return _month(date(year, month, 1))
    return None


def _month(day: date) -> Window:
    first = day.replace(day=1)
    following = (first + timedelta(days=32)).replace(day=1)
    return first, following - timedelta(days=1)


def is_relative(phrase: str) -> bool:
    """Whether `phrase` means something different depending on when it was said ("yesterday", "last Tuesday"),
    unlike a calendar date ("September 12")."""
    return not re.fullmatch(rf"(?:{_MONTHS}) \d{{1,2}}(?:st|nd|rd|th)?", phrase.strip().lower())
