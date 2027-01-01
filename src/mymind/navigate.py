"""Finding the note you mean by name ("delete Rafael's paella"), and what links to it."""

from __future__ import annotations

import re
from datetime import datetime

from .core.index import NoteRow
from .core.service import MemoryService
from .nlu.when import find_when
from .recall import Searcher

_FILLER = re.compile(
    r"^(?:the|my|a|an|that|this)\s+|^(?:card|note|page)\s+(?:for|about|on|called|named)\s+|(?:'s)?\s+(?:one|card|note|page)$",
    re.IGNORECASE,
)  # "the page for Annabel", "Annabel's page", "the note about Arrival"


def bare_name(target: str) -> str:
    """ "The page for Annabel" -> "Annabel"."""
    name = target.strip()
    while (shorter := _FILLER.sub("", name).strip()) != name:
        name = shorter
    return name


class Navigator:
    def __init__(self, memory: MemoryService, searcher: Searcher):
        self.memory = memory
        self.searcher = searcher

    def find(self, target: str, spoken_at: datetime) -> NoteRow | None:
        """The note named `target` (title, alias or file name), or else the card that best fits it, as a question."""
        if note := self.named(target):
            return note
        name = bare_name(target)
        hits = self.searcher.ask(name, find_when(name), spoken_at, limit=1)
        return hits[0].note if hits else None

    def named(self, target: str) -> NoteRow | None:
        """The note whose title, alias or file name is `target`."""
        candidates = (target.strip(), bare_name(target))
        return next((rows[0] for c in candidates if (rows := self.memory.index.resolve(c))), None)

    def cards_about(self, page: NoteRow) -> list[NoteRow]:
        """The cards that link to a page or list it as a person, place or project; newest first."""
        rows = [self.memory.index.get(b["id"]) for b in self.memory.index.backlinks(page.id)]
        cards = {r.path: r for r in rows if r is not None}
        return sorted(cards.values(), key=lambda r: r.day or "", reverse=True)
