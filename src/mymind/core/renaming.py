"""Renaming a note: the links that led to it are rewritten to its new title, and still read as they did."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import PurePosixPath
from typing import Any

from .card import ENTITY_FIELDS, ENTITY_FOLDERS, GENERATED, EntityKind, strip_wikilink
from .index import Index, NoteRow
from .markdown import SHOWN_LINK_RE, parse_card, render_frontmatter, split_frontmatter
from .naming import norm_key, safe_filename
from .vault import Vault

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
    """A note's text with each link that `led_here` pointed at `target`. In the text, links still show the words they
    did; the lists of people, places… at the top give the new name. Nothing else changes, and a summary made from its
    transcript still counts as made from it."""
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
        """The people, places… a card lists, in brackets or not: always by their page's own name, and once each."""
        if isinstance(value, list):
            moved = [in_list(v, kind) for v in value]
            return moved if moved == value else [v for i, v in enumerate(moved) if v not in moved[:i]]
        here = isinstance(value, str) and led_here(strip_wikilink(value), kind)
        return f"[[{target}]]" if here else value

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


class Renamer:
    """Works out what a new title changes: the note's file, and the notes with links to it. It writes nothing."""

    def __init__(self, vault: Vault, index: Index):
        self.vault = vault
        self.index = index

    def path_for(self, before: NoteRow, title: str) -> str:
        """Where a note belongs once it has this title: pages, and cards named for their title, are found by it. Raises
        TitleTakenError if you gave it a new title, and another page has that file."""
        path = PurePosixPath(before.path)
        titled = parse_card(self.vault.read(before.path)).title  # "" if it only goes by its file's name
        named_for_title = path.parts[0] in ENTITY_FOLDERS or path.stem == safe_filename(titled)
        to = path.with_name(f"{safe_filename(title)}.md").as_posix()
        if not named_for_title or to.casefold() == before.path.casefold():
            return before.path
        if self.vault.abs(to).exists():
            if title == before.title:  # you didn't ask for a new name: leave the file as it is
                return before.path
            raise TitleTakenError(title)
        return to

    def relinked(self, before: NoteRow, title: str, to: str, edited: Mapping[str, str] | None = None) -> dict[str, str]:
        """The new text of each note with a link that would no longer lead to `before`, once it has this title and
        path. A link that could also have meant another note is left as it is. `edited`: texts not written yet."""
        stem = PurePosixPath(to).stem
        lost = {norm_key(before.title), norm_key(PurePosixPath(before.path).stem)} - {norm_key(title), norm_key(stem)}
        if not lost:
            return {}
        others = {name: [n for n in self.index.resolve(name) if n.id != before.id] for name in lost}

        def led_here(name: str, kind: EntityKind | None) -> bool:
            if norm_key(name) not in lost:
                return False
            all_named = [before, *others[norm_key(name)]]
            return ([n for n in all_named if n.type == kind] or all_named) == [before]

        def free(name: str) -> bool:
            return linkable(name) and all(n.id == before.id for n in self.index.resolve(name))

        target = next((name for name in (title, stem) if free(name)), before.id)
        changes = {}
        for path in self.vault.iter_notes():
            rel = self.vault.rel(path)
            text = (edited or {}).get(rel) or path.read_text(encoding="utf-8", errors="replace")
            if any(name in norm_key(text) for name in lost) and (new := relink(text, led_here, target)) != text:
                changes[rel] = new
        return changes
