"""Renaming a note: the links that led to it are rewritten to its new title, and still read as they did."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from .card import ENTITY_FIELDS, GENERATED, EntityKind, strip_wikilink
from .markdown import SHOWN_LINK_RE, parse_card, render_frontmatter, split_frontmatter

LedHere = Callable[[str, EntityKind | None], bool]  # (name as linked, the kind of page meant if known)

_UNLINKABLE = re.compile(r"[\[\]|#\n]")  # what a [[link]]'s target can't contain


class TitleTakenError(Exception):
    """Another page already has the file the new title would need."""


def linkable(title: str) -> bool:
    return bool(title.strip()) and not _UNLINKABLE.search(title)


def link_to(target: str, shown: str, heading: str = "") -> str:
    """ "[[Alice Reyes|Alice]]"; just "[[Alice]]" when that's what it would show anyway."""
    return f"[[{target}{heading}]]" if shown == target else f"[[{target}{heading}|{shown}]]"


def relink(text: str, led_here: LedHere, target: str) -> str:
    """A note's text with each link that `led_here` pointed at `target`, showing the words it showed before. Nothing
    else changes, and a summary made from its transcript still counts as made from it."""
    meta, body = split_frontmatter(text)

    def in_text(s: str) -> str:
        def moved(m: re.Match[str]) -> str:
            name = m.group(1).strip()
            if not led_here(name, None):
                return m.group(0)
            heading = m.group(0)[2 + len(m.group(1)) :].split("|")[0].removesuffix("]]")
            return link_to(target, (m.group(2) or name).strip(), heading)

        return SHOWN_LINK_RE.sub(moved, s)

    def in_list(value: Any, kind: EntityKind) -> Any:
        """A person, place… listed by name, in brackets or not."""
        if isinstance(value, list):
            return [in_list(v, kind) for v in value]
        if not isinstance(value, str) or not led_here(strip_wikilink(value), kind):
            return value
        m = SHOWN_LINK_RE.fullmatch(value.strip())
        return link_to(target, ((m and m.group(2)) or strip_wikilink(value)).strip())

    def in_field(value: Any) -> Any:
        if isinstance(value, list):
            return [in_field(v) for v in value]
        return in_text(value) if isinstance(value, str) else value

    fields = {k: in_list(v, ENTITY_FIELDS[k]) if k in ENTITY_FIELDS else in_field(v) for k, v in meta.items()}
    new_body = in_text(body)
    if fields == meta and new_body == body:
        return text
    if made := _made_from(text, new_body, fields):
        fields[GENERATED] = made
    head = text.replace("\r\n", "\n").removesuffix(body) if fields == meta else render_frontmatter(fields)
    return head + new_body


def _made_from(text: str, new_body: str, fields: dict[str, Any]) -> dict[str, Any] | None:
    """The record of what the summary was made from, brought along with the links in it. None: nothing to bring."""
    old, made = parse_card(text), fields.get(GENERATED)
    if not isinstance(made, dict):
        return None
    now = parse_card(new_body)
    fresh = replace(now, meta={}).stamped().meta[GENERATED]
    kept = replace(old, meta={}).stamped().meta[GENERATED]
    return {k: fresh[k] if k in kept and made[k] == kept[k] else made[k] for k in made}
