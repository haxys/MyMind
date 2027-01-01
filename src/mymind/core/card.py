"""Domain model: a card (one memory or note), its links, and the entities it mentions.

Pure data; no file formats or storage here. Serialization lives in `markdown.py`.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any, Literal

from .naming import norm_key


class LinkKind(StrEnum):
    EXPLICIT = "explicit"  # listed under "## Links", usually with a reason
    MENTION = "mention"  # a [[wikilink]] anywhere else in the text


class EntityKind(StrEnum):
    PERSON = "person"
    PLACE = "place"
    PROJECT = "project"
    TOPIC = "topic"  # a page for anything else ("a page for sourdough")


TASK = "task"  # something to do: "remember to…", or something you said you'd do
CARD_TYPES = ("event", "thought", "fact", "quote", "recommendation", "idea", TASK)  # what a card can be

DUE = "due"  # frontmatter of a task: the day it's to be done by, if it has one
DONE = "done"  # and the day it was done; there but empty while it's still to do


class TaskState(StrEnum):
    OPEN = "open"
    DONE = "done"
    UNKNOWN = "unknown"  # its note doesn't say, so it's never read out as something still to do


# Frontmatter field and vault folder for each entity kind
ENTITY_FIELDS: dict[str, EntityKind] = {
    "people": EntityKind.PERSON,
    "places": EntityKind.PLACE,
    "projects": EntityKind.PROJECT,
    "topics": EntityKind.TOPIC,
}
ENTITY_FOLDERS = ENTITY_FIELDS  # the folders are named like the fields


@dataclass(frozen=True)
class Link:
    target: str
    reason: str | None = None
    kind: LinkKind = LinkKind.EXPLICIT
    shown: str | None = None  # the words shown for it, if not the target: "[[Alice Reyes|Alice]]"


@dataclass(frozen=True)
class EntityRef:
    kind: EntityKind
    name: str


INTERVIEW_HEADING = "## Interview"  # the section of a card that holds what you answered about it
_INTERVIEW = re.compile(rf"^{INTERVIEW_HEADING}[ \t]*$", re.MULTILINE)
_NEXT_SECTION = re.compile(r"^## ", re.MULTILINE)


def answered_section(question: str, answer: str, day: str) -> str:
    """One interview answer as written on a card: the question, the day it was answered, and your words."""
    words = "\n".join(f"\\{line}" if line.startswith("#") else line for line in answer.strip().split("\n"))
    return f"### {' '.join(question.split())}\n\n*{day}*\n\n{words}"  # (a "#" of yours isn't a heading)


BRING_UP = "bring_up"  # frontmatter: false on a note replays and interviews leave alone (a question still finds it)

GENERATED = "generated"  # frontmatter: fingerprints of the transcript and the summary made from it
SummaryState = Literal["untracked", "current", "rewrite", "stale"]


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:12]


def _as_list(value: Any) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    return [str(value)]


def strip_wikilink(text: str) -> str:
    """ "[[Annabel]]" -> "Annabel"; anything else is returned trimmed."""
    s = text.strip()
    if s.startswith("[[") and s.endswith("]]"):
        s = s[2:-2].split("|", 1)[0].split("#", 1)[0]
    return s.strip()


@dataclass
class Card:
    meta: dict[str, Any]
    title: str
    summary: str = ""
    raw: str = ""
    links: list[Link] = field(default_factory=list)
    extra: str = ""  # any other "## " sections, kept as written
    link_notes: str = ""  # lines under "## Links" that aren't links to notes, kept as written

    @property
    def id(self) -> str | None:
        value = self.meta.get("id")
        return str(value) if value else None

    @property
    def type(self) -> str:
        return str(self.meta.get("type") or "note")

    @property
    def task(self) -> TaskState | None:
        """Whether a task is done; None if this isn't a task."""
        if self.type != TASK:
            return None
        if DONE not in self.meta:
            return TaskState.UNKNOWN
        return TaskState.OPEN if self.meta[DONE] in (None, "", False) else TaskState.DONE

    def finished(self, day: str | None) -> Card:
        """This task, done on `day` (None: nobody knows which)."""
        return replace(self, meta={**self.meta, DONE: day or True})

    def still_to_do(self) -> Card:
        """This task, not done yet."""
        return replace(self, meta={**self.meta, DONE: None})

    @property
    def aliases(self) -> list[str]:
        return _as_list(self.meta.get("aliases"))

    @property
    def tags(self) -> list[str]:
        return _as_list(self.meta.get("tags"))

    @property
    def quiet(self) -> bool:
        """Marked "don't bring this up": only a question may find it."""
        return self.meta.get(BRING_UP) is False

    def kept_quiet(self, quiet: bool = True) -> Card:
        meta = {k: v for k, v in self.meta.items() if k != BRING_UP}
        return replace(self, meta={**meta, BRING_UP: False} if quiet else meta)

    def stamped(self) -> Card:
        """This card, noting that its summary was made from its transcript as they are now."""
        meta = {**self.meta, GENERATED: {"from": fingerprint(self.raw), "summary": fingerprint(self.summary)}}
        return replace(self, meta=meta)

    def summary_is_generated(self) -> bool:
        """The summary is still the one made from the transcript (you haven't edited it)."""
        made = self.meta.get(GENERATED)
        return isinstance(made, dict) and fingerprint(self.summary) == made.get("summary")

    def summary_state(self) -> SummaryState:
        """current: the transcript is as the summary was made from. rewrite: the transcript changed and the summary is
        untouched, so it can be made again. stale: both changed: your summary stays, but may now be out of date."""
        made = self.meta.get(GENERATED)
        if not isinstance(made, dict):
            return "untracked"  # written by hand, or before summaries were tracked
        if fingerprint(self.raw) == made.get("from"):
            return "current"
        return "rewrite" if self.summary_is_generated() else "stale"

    def with_answer(
        self, question: str, answer: str, day: str, named: Mapping[str, Iterable[str]] | None = None
    ) -> Card:
        """This card with an interview answer added, after any earlier ones; nothing already on it changes. `named`:
        whom and what the answer names, by frontmatter field ("people", "places"…), added to the card's."""
        section = answered_section(question, answer, day)
        extra = self.extra.strip()
        if found := _INTERVIEW.search(extra):
            after = _NEXT_SECTION.search(extra, found.end())
            end = after.start() if after else len(extra)
            extra = f"{extra[:end].rstrip()}\n\n{section}\n\n{extra[end:]}".strip()
        else:
            extra = f"{extra}\n\n{INTERVIEW_HEADING}\n\n{section}".strip()
        meta = dict(self.meta)
        for fld, names in (named or {}).items():
            listed = _as_list(meta.get(fld))
            known = {norm_key(n) for n in (self.title, *self.aliases, *map(strip_wikilink, listed))}
            if new := [f"[[{n}]]" for n in dict.fromkeys(names) if norm_key(n) not in known]:
                meta[fld] = [*listed, *new]
        return replace(self, meta=meta, extra=extra)

    def rename_entity(self, old: str, new: str, kinds: Collection[EntityKind] = tuple(EntityKind)) -> Card:
        """This card with `old` as a person, place or project (of these kinds) changed to `new`."""
        meta, key = dict(self.meta), norm_key(old)
        for fld, kind in ENTITY_FIELDS.items():
            if kind in kinds and fld in meta:
                values = [f"[[{new}]]" if norm_key(strip_wikilink(v)) == key else v for v in _as_list(meta[fld])]
                meta[fld] = list(dict.fromkeys(values))
        return replace(self, meta=meta)

    def entity_refs(self) -> list[EntityRef]:
        """People, places and projects listed in the frontmatter."""
        refs = []
        for fld, kind in ENTITY_FIELDS.items():
            for value in _as_list(self.meta.get(fld)):
                if name := strip_wikilink(value):
                    refs.append(EntityRef(kind, name))
        return refs


@dataclass
class CardDraft:
    """What a new card is made from (a parameter object for `MemoryService.remember`)."""

    title: str
    summary: str = ""
    raw: str = ""
    type: str = "thought"
    occurred: str | None = None
    due: str | None = None  # for a task
    people: list[str] = field(default_factory=list)
    places: list[str] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)  # named events included
    tags: list[str] = field(default_factory=list)
    links: list[Link] = field(default_factory=list)
    extra: str = ""  # further "## " sections
    source: str = "voice"
    device: str | None = None

    def to_card(self, card_id: str, created: str) -> Card:
        meta: dict[str, Any] = {
            "id": card_id,
            "type": self.type,
            "created": created,
            "occurred": self.occurred,
            **({DUE: self.due, DONE: None} if self.type == TASK else {}),
            "people": [f"[[{p}]]" for p in self.people] or None,
            "places": [f"[[{p}]]" for p in self.places] or None,
            "topics": [f"[[{t}]]" for t in self.topics] or None,
            "tags": self.tags or None,
            "source": self.source,
            "device": self.device,
        }
        return Card(
            meta=meta, title=self.title, summary=self.summary, raw=self.raw, links=list(self.links), extra=self.extra
        )
