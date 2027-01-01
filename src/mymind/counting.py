"""Counting what happened, and finding when it last did (design §9).

The search gathers every note that may be about it, the model says yes or no to each by itself, and the yeses are added
up here. The likeliest notes are asked about first, and a long run of noes ends it: the rest are less likely still.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime

from .core.card import EntityKind
from .core.index import NoteRow
from .core.markdown import parse_card
from .nlu.asked import Asked, Asks
from .nlu.llm import LlmClient
from .nlu.tally import happened
from .nlu.when import ENGLISH, find_when, when_window
from .phrasing import as_note
from .recall import Hit, Searcher, is_copy

NOES = 8  # as many in a row, and the rest are taken to be noes too
SECONDS = 40  # of asking: clients wait 90 for a reply
SOON = 5  # with no more notes than this to ask about, the answer comes soon enough without "Let me count"


@dataclass(frozen=True)
class Tally:
    asks: Asks
    hits: list[Hit]  # those that count, newest first
    event: str  # what was counted
    more: bool  # time ran out: there may be more


class Counter:
    def __init__(self, searcher: Searcher, clock: Callable[[], float] = time.monotonic):
        self.searcher = searcher
        self.clock = clock

    def count(  # noqa: PLR0913, PLR0917 - what is asked, by whom, and what to do meanwhile
        self,
        llm: LlmClient,
        question: str,
        asked: Asked,
        spoken_at: datetime,
        language: str,
        name: str | None,
        meanwhile: Callable[[], None],
    ) -> Tally | None:
        """The notes that `question` counts; None if there are none. `meanwhile`
        is called if it will take a while. Raises LlmError if the model stops answering: part of a count is no count."""
        event = asked.event or question
        phrase = find_when(question, language) or asked.when
        # In other languages code only knows days, and would take "im Mai" for one: the model minds the time then
        window = when_window(phrase, spoken_at) if language == ENGLISH else None
        today = spoken_at.date()
        likely = [h for h in self.searcher.gather(question, event, window) if _past(h.note, today)]
        if len(likely) > SOON:
            meanwhile()
        only_when = phrase if window is None else None

        def counts(note: NoteRow) -> bool:
            shown = as_note(note, today, question=event)
            return happened(llm, question, event, shown, self._details(note), name, only_when)

        return self._add_up(asked.asks, event, likely, counts)

    def _add_up(self, asks: Asks, event: str, likely: list[Hit], counts: Callable[[NoteRow], bool]) -> Tally | None:
        yes: list[Hit] = []
        noes, more, until = 0, False, self.clock() + SECONDS
        for hit in likely:
            if noes == NOES:
                break
            if self.clock() > until:
                more = True
                break
            note = hit.note
            if any(note.day == h.note.day and is_copy(note, h.note) for h in yes):
                continue  # the same thing, noted twice
            if asks == Asks.WHEN_LAST and yes and (note.day or "") <= (yes[-1].note.day or ""):
                continue  # can't be the last
            if counts(note):
                yes.append(hit)
                noes = 0
            else:
                noes += 1
        yes.sort(key=lambda h: h.note.day or "", reverse=True)
        return Tally(asks, yes, event, more) if yes else None

    def _details(self, note: NoteRow) -> str:
        """Who and where a card is about, and its tags: its words alone may say only "Evening at Summit"."""
        try:
            card = parse_card(self.searcher.memory.vault.read(note.path))
        except OSError:  # deleted since it was found
            return ""
        refs = card.entity_refs()
        lines = {
            "with": [r.name for r in refs if r.kind == EntityKind.PERSON],
            "at": [r.name for r in refs if r.kind == EntityKind.PLACE],
            "tags": card.tags,
        }
        return "".join(f"{k}: {', '.join(v)}\n" for k, v in lines.items() if v)


def _past(note: NoteRow, today: date) -> bool:
    """Something that may have happened by now: not a page, nor a day still to come."""
    return not note.is_page and note.day is not None and note.day <= today.isoformat()
