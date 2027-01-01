"""Taking a note: a card drafted from what was said, its names matched against the vault, and what to ask about them."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from .core.card import TASK, CardDraft, EntityKind
from .core.service import MemoryService
from .dialogue import GuessName, NewName, Question, Turn
from .nlu.intents import Remember
from .nlu.names import Match, NameMatch, NameResolver, names_in
from .nlu.when import resolve_when
from .phrasing import as_sentence, placeholder_title


class NoteTaker:
    def __init__(self, memory: MemoryService, has_model: Callable[[], bool]):
        """`has_model`: whether a model picks out the names; without one, only names the vault knows are found."""
        self.memory = memory
        self.has_model = has_model
        self.names = NameResolver(memory.index)

    def draft(self, intent: Remember, turn: Turn, *, about: str | None = None) -> tuple[CardDraft, list[NameMatch]]:
        """A new card from what was said, and the names in it as matched against the vault. `about`: the subject of
        the interview question it answers, if it does."""
        people, places = intent.people, intent.places
        if not (people or places) and not self.has_model():
            people, places = names_in(intent.text, self.memory.index.entities())
        matches = [self.names.resolve(n, EntityKind.PERSON, about) for n in people]
        matches += [self.names.resolve(n, EntityKind.PLACE) for n in places]
        matches += [self.names.resolve(n, EntityKind.TOPIC) for n in intent.events]

        named: dict[EntityKind, list[str]] = {EntityKind.PERSON: [], EntityKind.PLACE: [], EntityKind.TOPIC: []}
        for m in matches:
            named.setdefault(m.kind, []).append(m.name if m.status == Match.KNOWN else m.heard)
        today, to_do = turn.when.date(), intent.type == TASK
        day = resolve_when(intent.when, turn.when, future=to_do, language=turn.language)
        due = day.isoformat() if to_do and day and day >= today else None  # (a day gone by is when you promised it)
        draft = CardDraft(
            title=intent.title or placeholder_title(intent.text),
            summary=as_sentence(intent.text),
            raw=turn.said.strip(),
            type=intent.type or "thought",
            occurred=None if to_do else (day or today).isoformat(),
            due=due,
            people=list(dict.fromkeys(named[EntityKind.PERSON])),
            places=list(dict.fromkeys(named[EntityKind.PLACE])),
            topics=list(dict.fromkeys(named[EntityKind.TOPIC])),
            tags=list(intent.tags),
            source="voice",
            device=turn.device,
        )
        return self._about_you(draft, intent, turn), matches

    def _about_you(self, draft: CardDraft, intent: Remember, turn: Turn) -> CardDraft:
        """Something about you is linked to your About Me page, made the first time it's needed (design §8.2)."""
        if not intent.about_me:
            return draft
        page = self.memory.index.at(self.memory.about_me(turn.say("about_me_title"), turn.device))
        name = page.title if page else turn.say("about_me_title")
        return replace(draft, people=list(dict.fromkeys([*draft.people, name])))

    def save(self, draft: CardDraft, turn: Turn) -> str:
        """Save a card, now the one being talked about. Returns its path."""
        _, rel = self.memory.remember(draft, created=turn.when)
        turn.session.go(rel)
        return rel

    @staticmethod
    def questions(rel: str, matches: list[NameMatch]) -> list[Question]:
        """What to check about the names in what was saved: the uncertain ones, then the new."""
        guesses: list[Question] = [
            GuessName(rel, m.heard, m.name, m.kind, m.others) for m in matches if m.status == Match.MAYBE
        ]
        new: list[Question] = [NewName(rel, m.name, m.kind) for m in matches if m.status == Match.NEW]
        return guesses + new
