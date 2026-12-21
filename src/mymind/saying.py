"""What MyMind says, in the listener's language (design §8.1).

Every spoken reply is an entry in a reply file (`replies/en.yaml`): a template with named placeholders, plural forms
where a number is said, and the language's own small tables (how a date is said, first person turned into second).
Lists, weekday and month names and which plural form a number takes come from Babel's offline locale data.

A reply file must have every entry English has, with the same placeholders, so a gap is found when it's loaded
rather than mid-sentence. A language without a reply file is answered in English.
"""

from __future__ import annotations

import logging
import re
import string
from collections.abc import Mapping, Sequence
from datetime import date
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Any

import yaml
from babel import Locale, UnknownLocaleError
from babel.dates import format_date
from babel.lists import format_list

log = logging.getLogger(__name__)

ENGLISH = "en"
REPLIES = "replies"  # the folder, in the state folder, for your own reply files
PLURAL_FORMS = ("zero", "one", "two", "few", "many", "other")
_TABLES = ("second_person",)  # word lists, not sentences: their keys and values are the language's own


class ReplyFileError(ValueError):
    """A reply file that can't be used: caught when it is loaded."""


def _fields(template: str) -> set[str]:
    return {name for _, name, _, _ in string.Formatter().parse(template) if name}


def _shape(entries: Mapping[str, Any]) -> dict[str, set[str]]:
    """Each sentence's placeholders (a plural entry's, across its forms)."""
    shape: dict[str, set[str]] = {}
    for key, value in entries.items():
        if key in _TABLES:
            continue
        forms = value.values() if isinstance(value, dict) else [value]
        shape[key] = set().union(*(_fields(str(f)) for f in forms))
    return shape


class Replies:
    def __init__(self, language: str, entries: Mapping[str, Any]):
        self.language = language
        self._entries = dict(entries)
        try:
            self._locale = Locale.parse(language)
        except (UnknownLocaleError, ValueError) as e:
            raise ReplyFileError(f"{language}: not a language Babel knows") from e
        person = {str(k).lower(): str(v) for k, v in (self._entries.get("second_person") or {}).items()}
        self._person = person
        self._person_re = (
            re.compile(
                r"(?<![\w'])(" + "|".join(sorted(map(re.escape, person), key=len, reverse=True)) + r")(?![\w'])",
                re.IGNORECASE,
            )
            if person
            else None
        )

    @classmethod
    def from_yaml(cls, language: str, text: str, english: Replies | None = None) -> Replies:
        """Read a reply file, checked against English (`english`; None: this is English)."""
        try:
            entries = yaml.safe_load(text) or {}
        except yaml.YAMLError as e:
            raise ReplyFileError(f"{language}: {e}") from e
        if not isinstance(entries, dict):
            raise ReplyFileError(f"{language}: should map each reply's name to what is said")
        for key, value in entries.items():
            if isinstance(value, dict) and key not in _TABLES and "other" not in value:
                raise ReplyFileError(f"{language}: {key} needs an 'other' form")
        if english is not None:
            _check(language, entries, english._entries)
        return cls(language, entries)

    def __call__(self, key: str, /, **values: object) -> str:
        """The reply `key`, its placeholders filled in."""
        template = self._entries[key]
        if isinstance(template, dict):
            raise KeyError(f"{key} has plural forms: use count()")
        return str(template).format(**values)

    def count(self, key: str, n: int, /, **values: object) -> str:
        """The reply `key` in the plural form `n` takes; `{n}` is the number."""
        forms = self._entries[key]
        form = self._locale.plural_form(n)
        return str(forms.get(form, forms["other"])).format(n=n, **values)

    def join(self, items: Sequence[str]) -> str:
        """ "Annabel, Theo and Mia", the language's way."""
        return format_list(list(items), locale=self._locale) if items else ""

    def date(self, day: date, today: date) -> str:
        """A date the way people say it: "Yesterday", "Thursday the 17th", "October 4th", "May 14th, 2023"."""
        delta = (day - today).days
        relative = {0: "today", -1: "yesterday", 1: "tomorrow"}
        if delta in relative:
            return self(relative[delta])
        n = self._ordinal(day.day)
        weekday = format_date(day, "EEEE", locale=self._locale)
        month = format_date(day, "MMMM", locale=self._locale)
        if abs(delta) < 7:
            return self("date_this_week", weekday=weekday, day=n, month=month)
        if day.year == today.year:
            return self("date_this_year", weekday=weekday, day=n, month=month)
        return self("date_other_year", weekday=weekday, day=n, month=month, year=day.year)

    def _ordinal(self, n: int) -> str:
        forms = self._entries["ordinal"]
        return str(forms.get(self._locale.ordinal_form(n), forms["other"])).format(n=n)

    def second_person(self, text: str) -> str:
        """First person in your notes as second person ("my wife" -> "your wife"); quotes stay as said."""
        if self._person_re is None:
            return text
        pattern = self._person_re
        parts = re.split(r'("[^"]*")', text)
        return "".join(
            p if p.startswith('"') else pattern.sub(lambda m: self._person[m.group(1).lower()], p) for p in parts
        )


def _check(language: str, entries: Mapping[str, Any], english: Mapping[str, Any]) -> None:
    ours, theirs = _shape(entries), _shape(english)
    if missing := sorted(set(theirs) - set(ours)):
        raise ReplyFileError(f"{language}: missing {', '.join(missing)}")
    if extra := sorted(set(ours) - set(theirs)):
        raise ReplyFileError(f"{language}: English has no {', '.join(extra)}")
    for key, fields in theirs.items():
        if ours[key] != fields:
            want = ", ".join(sorted(fields)) or "none"
            raise ReplyFileError(f"{language}: {key} should have the placeholders {want}")


def _read(language: str, folder: Path | None = None) -> str | None:
    """A reply file: yours (in `folder`) before the one that ships."""
    yours = folder / f"{language}.yaml" if folder else None
    if yours and yours.is_file():
        return yours.read_text(encoding="utf-8")
    file = resources.files("mymind").joinpath("replies", f"{language}.yaml")
    return file.read_text(encoding="utf-8") if file.is_file() else None


@cache
def replies_for(language: str, folder: Path | None = None) -> Replies:
    """The replies in `language`; English if it has no reply file (or if the file is broken, which is logged).
    `folder`: where your own reply files are (`mymind translate-replies` drafts them there)."""
    if language == ENGLISH:
        return Replies.from_yaml(ENGLISH, _read(ENGLISH) or "")
    english = replies_for(ENGLISH)
    text = _read(language, folder)
    if text is None:
        log.info("no replies in %r yet: answering in English", language)
        return english
    try:
        return Replies.from_yaml(language, text, english)
    except ReplyFileError as e:
        log.error("reply file unusable, answering in English: %s", e)
        return english


def languages(folder: Path | None = None) -> tuple[str, ...]:
    """The languages MyMind can answer in: those that ship, and yours in `folder`."""
    shipped = resources.files("mymind").joinpath("replies")
    names = [f.name for f in shipped.iterdir()] + (
        [f.name for f in folder.iterdir()] if folder and folder.is_dir() else []
    )
    return tuple(sorted({n.removesuffix(".yaml") for n in names if n.endswith(".yaml")}))
