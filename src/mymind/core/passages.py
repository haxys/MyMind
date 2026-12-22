"""A note's text in pieces: by section, so a long note is searched and read by its parts, not just its opening."""

from __future__ import annotations

import re
from collections.abc import Iterator

from .stopwords import STOPWORDS

HEADING = re.compile(r"^(#{2,6})\s+\S")
WORD = re.compile(r"\w+")


def terms(text: str) -> set[str]:
    """The words that tell what `text` is about."""
    return {w for w in WORD.findall(text.lower()) if w not in STOPWORDS and len(w) > 1}


def passages(text: str, size: int) -> list[str]:
    """`text` cut at its headings, each piece under the headings it belongs to; a section longer than `size`
    characters is cut again between paragraphs. Every word is in some piece."""
    out: list[str] = []
    for headings, body in _sections(text):
        out += ["\n".join([*headings, part]).strip() for part in _packed(body, size)]
    return out


def excerpt(text: str, about: str, limit: int) -> str:
    """At most `limit` characters of `text`: all of it if it fits, else the passages that share the most words with
    `about` (its opening, when none do), in the order they were written."""
    if len(text) <= limit:
        return text
    wanted = terms(about)
    pieces = passages(text, max(1, limit // 2))
    best = sorted(range(len(pieces)), key=lambda i: (-len(wanted & terms(pieces[i])), i))
    chosen, left = [], limit
    for i in best:
        if len(pieces[i]) + 1 <= left:
            chosen.append(i)
            left -= len(pieces[i]) + 1
    if not chosen:
        return pieces[best[0]][:limit]
    return "\n".join(pieces[i] for i in sorted(chosen))


def _sections(text: str) -> Iterator[tuple[list[str], str]]:
    """Each section's headings, outermost first, and what is written under the last of them. A heading with only
    smaller headings under it is no section of its own."""
    headings: list[tuple[int, str]] = []
    body: list[str] = []
    bare = False  # the last heading has nothing under it yet
    for line in text.split("\n"):
        if m := HEADING.match(line):
            level = len(m.group(1))
            if "".join(body).strip() or (bare and level <= headings[-1][0]):
                yield [h for _, h in headings], "\n".join(body).strip()
            headings = [*((n, h) for n, h in headings if n < level), (level, line.strip())]
            body, bare = [], True
        else:
            body.append(line)
            bare = bare and not line.strip()
    if "".join(body).strip() or bare:
        yield [h for _, h in headings], "\n".join(body).strip()


def _packed(body: str, size: int) -> list[str]:
    """Paragraphs together, up to `size` characters a piece; a paragraph longer than that is cut."""
    pieces = [""]
    for paragraph in re.split(r"\n\s*\n", body):
        for start in range(0, max(1, len(paragraph)), size):
            part = paragraph[start : start + size]
            if pieces[-1] and len(pieces[-1]) + len(part) > size:
                pieces.append(part)
            else:
                pieces[-1] = f"{pieces[-1]}\n\n{part}".strip()
    return pieces
