"""Which person, place or project did they mean? Names from speech, matched against the vault.

Exact matches (title, alias or a name used before) are known. A close spelling is offered as a guess to confirm,
because speech recognition mishears names ("Anabel" for Annabel). Anything else is new.
Spelling is compared twice: as written, and after a light "sounds like" normalisation (Ch→K, Ph→F, …), since
recognisers spell the same sound differently.

A first name alone means the one person with a page who has it. If several do, each is offered, every time, so a new
Alice is never taken for the one you knew first. No alias is ever made from the answer.

A question is different: `names_in` only takes names the vault knows exactly, by title or alias. Asking about
Andy must never search Annabel's cards.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from rapidfuzz import fuzz

from ..core.card import EntityKind
from ..core.index import Index, KnownEntity
from ..core.naming import norm_key

GUESS_SCORE = 85  # out of 100; below this a name is treated as new
MIN_GUESS_LEN = 4  # short names are too easy to confuse ("Al" ~ "Ali")


_SOUNDS = [
    (r"^ch(?=r)", "k"),  # Annabel ~ Anabel
    (r"ph", "f"),
    (r"ck", "k"),
    (r"c(?=[aou])", "k"),
    (r"qu", "kw"),
    (r"y", "i"),
    (r"(.)\1", r"\1"),  # doubled letters
]


def sounds_like(key: str) -> str:
    for pattern, repl in _SOUNDS:
        key = re.sub(pattern, repl, key)
    return key


def similarity(a: str, b: str) -> float:
    return max(fuzz.ratio(a, b), fuzz.ratio(sounds_like(a), sounds_like(b)))


class Match(StrEnum):
    KNOWN = "known"
    MAYBE = "maybe"  # a guess: ask before using it
    NEW = "new"


@dataclass(frozen=True)
class NameMatch:
    heard: str
    status: Match
    name: str  # the vault's spelling if known or guessed, else what was heard
    kind: EntityKind
    has_page: bool = False
    others: tuple[str, ...] = ()  # further guesses, for when it isn't `name`


class NameResolver:
    def __init__(self, index: Index):
        self.index = index

    def resolve(self, heard: str, kind: EntityKind, about: str | None = None) -> NameMatch:
        """`about`: who is being talked about (an interview's subject), whom their first name alone means."""
        key = norm_key(heard)
        entities = self.index.entities()
        if kind == EntityKind.PERSON:
            namesakes = [e for e in entities if e.has_page and _first_name(e) == key]
            only = namesakes if len(namesakes) == 1 else [e for e in namesakes if about and e.name == about]
            if only:
                return NameMatch(heard, Match.KNOWN, only[0].name, kind, has_page=True)
            if namesakes:
                first, *others = sorted(namesakes, key=lambda e: (norm_key(e.name) != key, e.name))
                return NameMatch(heard, Match.MAYBE, first.name, kind, True, tuple(e.name for e in others))
        for e in entities:
            if key in e.keys:
                return NameMatch(heard, Match.KNOWN, e.name, EntityKind(e.kind), e.has_page)
        if len(key) >= MIN_GUESS_LEN and (best := self._closest(key, entities)):
            return NameMatch(heard, Match.MAYBE, best.name, EntityKind(best.kind), best.has_page)
        return NameMatch(heard, Match.NEW, heard.strip(), kind)

    @staticmethod
    def _closest(key: str, entities: list[KnownEntity]) -> KnownEntity | None:
        scored = [(max(similarity(key, k) for k in e.keys), e) for e in entities]
        score, best = max(scored, key=lambda s: s[0], default=(0.0, None))
        return best if score >= GUESS_SCORE else None


def _first_name(entity: KnownEntity) -> str | None:
    return norm_key(entity.name).split(" ")[0] if entity.kind == EntityKind.PERSON else None


def names_in(text: str, entities: Iterable[KnownEntity]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The known people and places that `text` mentions by name or alias, as (people, places). A name inside a longer
    one isn't mentioned ("Alice" in "Alice Reyes"); a first name alone is everyone's who has it."""
    lowered = text.lower()
    known = [e for e in entities if e.kind in (EntityKind.PERSON, EntityKind.PLACE)]
    spans = {
        (m.start(), m.end(), k): None
        for e in known
        for k in e.keys
        for m in re.finditer(rf"(?<!\w){re.escape(k)}(?!\w)", lowered)
    }
    said = {k for a, b, k in spans if not any(c <= a and b <= d and d - c > b - a for c, d, _ in spans)}
    named = [e for e in known if said & e.keys or (_first_name(e) in said and e.has_page)]
    people = dict.fromkeys(e.name for e in named if e.kind == EntityKind.PERSON)
    places = dict.fromkeys(e.name for e in named if e.kind == EntityKind.PLACE)
    return tuple(people), tuple(places)
