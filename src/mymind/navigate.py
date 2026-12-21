"""Finding the note you mean by name ("open Rafael", "follow Lisbon"), and what links to it."""

from __future__ import annotations

import re
from datetime import datetime

from rapidfuzz import fuzz

from .core.index import ENTITY_TYPES, NoteRow
from .core.naming import norm_key
from .core.service import MemoryService, NoteLink
from .nlu.when import find_when
from .recall import Searcher

_FILLER = re.compile(
    r"^(?:the|my|a|an|that|this)\s+|^(?:card|note|page)\s+(?:for|about|on|called|named)\s+|(?:'s)?\s+(?:one|card|note|page)$",
    re.IGNORECASE,
)  # "the page for Annabel", "Annabel's page", "the note about Arrival"
SAME_LINK = 80  # how alike a spoken name and a link must be (rapidfuzz, 0-100)


def is_page(note: NoteRow) -> bool:
    """A person's, place's or project's page, rather than a card."""
    return note.type in ENTITY_TYPES


class Navigator:
    def __init__(self, memory: MemoryService, searcher: Searcher):
        self.memory = memory
        self.searcher = searcher

    def find(self, target: str, spoken_at: datetime) -> NoteRow | None:
        """The note named `target` (title, alias or file name), or else the card that best fits it, as a question."""
        name = target.strip()
        while (shorter := _FILLER.sub("", name).strip()) != name:
            name = shorter
        for candidate in (target.strip(), name):
            if rows := self.memory.index.resolve(candidate):
                return rows[0]
        hits = self.searcher.ask(name, find_when(name), spoken_at, limit=1)
        return hits[0].note if hits else None

    def follow(self, rel: str, target: str) -> NoteLink | None:
        """The link on note `rel` that `target` names: exactly, or close enough ("Lisbon" for "Lisbon 2023 trip")."""
        links = [ln for ln in self.memory.links(self.memory.vault.read(rel)) if ln.path]
        wanted = norm_key(target)
        for ln in links:
            if norm_key(ln.target) == wanted:
                return ln
        scored = [(fuzz.token_set_ratio(wanted, norm_key(ln.target)), ln) for ln in links]
        best = max(scored, default=None, key=lambda s: s[0])
        return best[1] if best and best[0] >= SAME_LINK else None

    def cards_about(self, page: NoteRow) -> list[NoteRow]:
        """The cards that link to a page or list it as a person, place or project; newest first."""
        rows = [self.memory.index.get(b["id"]) for b in self.memory.index.backlinks(page.id)]
        cards = {r.path: r for r in rows if r is not None}
        return sorted(cards.values(), key=lambda r: r.day or "", reverse=True)
