"""Combining two edits of a note made at the same time: yours, and one made meanwhile (an interview answer, say)."""

from __future__ import annotations

from collections.abc import Iterator
from difflib import SequenceMatcher
from typing import Any

from .markdown import render_frontmatter, split_frontmatter


class ClashError(Exception):
    """Both edits change the same part, so neither can be kept without losing some of the other."""


def merge(base: str, yours: str, theirs: str) -> str:
    """`base` with both edits made to it. Where both add something at the same place, yours comes first. Raises
    ClashError if they change the same lines, or the same field, differently."""
    base, yours, theirs = (_ended(text) for text in (base, yours, theirs))
    if yours in (base, theirs):
        return theirs
    if theirs == base:
        return yours
    (_, base_body), (_, your_body), (_, their_body) = (split_frontmatter(t) for t in (base, yours, theirs))
    head = _merged_head(*((t, t.removesuffix(split_frontmatter(t)[1])) for t in (base, yours, theirs)))
    return head + "".join(_merged_lines(_lines(base_body), _lines(your_body), _lines(their_body)))


def _ended(text: str) -> str:
    return text.replace("\r\n", "\n").rstrip("\n") + "\n"


def _lines(text: str) -> list[str]:
    return text.splitlines(keepends=True)


def _merged_head(base: tuple[str, str], yours: tuple[str, str], theirs: tuple[str, str]) -> str:
    """The frontmatter, field by field; each argument is a note and its frontmatter as written."""
    if yours[1] == base[1]:
        return theirs[1]
    if theirs[1] in (base[1], yours[1]):
        return yours[1]
    was, your, their = (split_frontmatter(text)[0] for text, _ in (base, yours, theirs))
    fields = {k: _merged_value(was.get(k), your.get(k), their.get(k)) for k in {**their, **your, **was}}
    return render_frontmatter({k: v for k, v in fields.items() if v is not None})


def _merged_value(was: Any, your: Any, their: Any) -> Any:
    if your in (was, their):
        return their
    if their == was:
        return your
    before, yours, theirs = (v or [] for v in (was, your, their))
    if not (isinstance(before, list) and isinstance(yours, list) and isinstance(theirs, list)):
        raise ClashError
    kept = [v for v in theirs if v in yours or v not in before]  # without what you took off the list
    return kept + [v for v in yours if v not in kept and v not in before]


Hunk = tuple[int, int, list[str]]  # lines start to end of the base become these


def _hunks(base: list[str], edited: list[str]) -> Iterator[Hunk]:
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, base, edited, autojunk=False).get_opcodes():
        if tag != "equal":
            yield i1, i2, edited[j1:j2]


def _merged_lines(base: list[str], yours: list[str], theirs: list[str]) -> Iterator[str]:
    your_hunks, their_hunks = list(_hunks(base, yours)), list(_hunks(base, theirs))
    their_hunks = [h for h in their_hunks if h not in your_hunks]  # the same change, made twice
    if any(a[0] < b[1] and b[0] < a[1] for a in your_hunks for b in their_hunks):
        raise ClashError
    at = 0
    for start, end, lines in sorted([*your_hunks, *their_hunks], key=lambda h: h[:2]):  # stable: yours first
        yield from base[at:start]
        yield from lines
        at = end
    yield from base[at:]
