"""Utterance -> intent. Rules first (instant); the model only when rules can't tell, or to fill in a memory's details.

Without a model (not installed, not running, or failing) rules still work: that's degradation tier 0 (design §12).
"""

from __future__ import annotations

import logging
import re
from dataclasses import replace
from typing import Any

from ..core.card import CARD_TYPES
from .intents import AddPage, Intent, InterviewAnswer, Open, Recall, Remember, Unknown, Unsupported
from .llm import LlmClient, LlmError
from .rules import parse_rules
from .when import find_when

log = logging.getLogger(__name__)

CONTROL_INTENTS = ("open", "link", "undo")
_STRINGS = {"type": "array", "items": {"type": "string"}}
_FIELDS: dict[str, Any] = {
    "title": {"type": "string"},
    "type": {"type": "string", "enum": list(CARD_TYPES)},
    "when": {"type": ["string", "null"]},
    "people": _STRINGS,
    "places": _STRINGS,
    "tags": _STRINGS,
}
ENRICH_SCHEMA: dict[str, Any] = {"type": "object", "properties": _FIELDS, "required": list(_FIELDS)}
PARSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"intent": {"type": "string", "enum": ["remember", "recall", *CONTROL_INTENTS, "other"]}, **_FIELDS},
    "required": ["intent", *_FIELDS],
}

_DETAILS = """For a memory, also give:
- title: at most 8 words, in the speaker's terms, no final full stop.
- type: one of event, thought, fact, quote, recommendation, idea, task.
- when: the time phrase exactly as said ("the other day", "last Tuesday"), or null. Do not compute dates.
- people, places: names exactly as said, only those mentioned. Never invent any.
- tags: up to 3 short lowercase topic words."""

PARSE_PROMPT = f"""You read one thing a person said to their personal memory assistant and classify it.
intent is one of:
- remember: they are telling something to keep (an event, thought, fact, plan, recommendation).
- recall: they are asking about something from the past.
- open: they ask to show or open a person, place or note.
- link: they connect two things ("that reminds me of ...", "link this to ...").
- undo: they want to undo the last change.
- other: anything else.
{_DETAILS}
Reply with JSON only."""

ANSWERS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"answers": {"type": "boolean"}, **_FIELDS},
    "required": ["answers", *_FIELDS],
}
ANSWERS_PROMPT = f"""A personal memory assistant asked a person a question about their life, and you read what they
said next.
- answers: true if it answers the question, even partly or in other words, including when it refers back to what
  was asked about as "there", "it", "he", "she" or "them" ("We had our first date there" answers "What's the story
  behind the old mill?"). False if it is something else: a question or request to the assistant, something
  unrelated they want kept, or "I don't know".
{_DETAILS}
Reply with JSON only."""

PAGE_KIND_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"kind": {"type": "string", "enum": ["person", "place", "project", "topic"]}},
    "required": ["kind"],
}
PAGE_KIND_PROMPT = """A person asked their memory assistant for a page about the name or phrase you are given.
kind is:
- person: only if it is clearly a person's name.
- place: only if it is clearly a place (a town, a restaurant, a park, someone's house).
- project: only if it is clearly a project they are working on.
- topic: anything else, or if unsure.
Reply with JSON only."""

ENRICH_PROMPT = f"""You read one memory a person asked their memory assistant to keep.
{_DETAILS}
Reply with JSON only."""


def _text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip().rstrip(".").strip()
    return cleaned or None


def _names(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    seen: dict[str, str] = {}
    for item in value:
        if (name := _text(item)) is not None:
            seen.setdefault(name.lower(), name)
    return tuple(seen.values())


def _said(phrase: str, text: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(phrase)}", text, re.IGNORECASE) is not None


def _when(phrase: str | None, text: str) -> str | None:
    """The model's time phrase if it was actually said; otherwise whatever time phrase the words contain."""
    return phrase if phrase and _said(phrase, text) else find_when(text)


def _remember(text: str, data: dict[str, Any]) -> Remember:
    """The model's reading, kept only where it is grounded in what was said (small models invent dates and names)."""
    kind = data.get("type")
    return Remember(
        text=text,
        title=_text(data.get("title")),
        type=kind if kind in CARD_TYPES else None,
        when=_when(_text(data.get("when")), text),
        people=tuple(n for n in _names(data.get("people")) if _said(n, text)),
        places=tuple(n for n in _names(data.get("places")) if _said(n, text)),
        tags=tuple(t.lower() for t in _names(data.get("tags")))[:3],
    )


def _maybe_answer(intent: Intent, text: str) -> bool:
    """A rule took it for a question, but it may be an answer that starts like one ("When we moved in, …")."""
    return isinstance(intent, Recall) and not text.rstrip().endswith("?")


class Parser:
    def __init__(self, llm: LlmClient | None):
        self.llm = llm

    def parse(self, text: str, answering: str | None = None, *, confirming: bool = False) -> Intent:
        """`answering`: the interview question waiting for an answer, if any. What the rules don't recognise is then
        the answer, unless the model says it isn't. `confirming`: a yes-or-no question is waiting."""
        intent = parse_rules(text, confirming=confirming)
        if answering and (intent is None or _maybe_answer(intent, text)):
            intent = self._answer(text, answering) or intent
        if intent is None:
            intent = self._classify(text)  # a memory comes back with its details filled in
        elif isinstance(intent, Remember):
            intent = self._enrich(intent)
        elif isinstance(intent, AddPage) and intent.kind is None:
            intent = replace(intent, kind=self._page_kind(intent.name))
        if isinstance(intent, Recall):  # names and times in a question are matched in code, not by the model
            return replace(intent, when=find_when(intent.question))
        return intent

    def _ask(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any] | None:
        if self.llm is None:
            return None
        try:
            return self.llm.complete_json(system, user, schema)
        except LlmError as e:
            log.warning("model unavailable, using rules only: %s", e)
            return None

    def _enrich(self, intent: Remember) -> Remember:
        data = self._ask(ENRICH_PROMPT, intent.text, ENRICH_SCHEMA)
        if data is None:
            return replace(intent, when=find_when(intent.text))
        enriched = _remember(intent.text, data)
        return replace(  # a rule's certainty beats the model's guess
            enriched,
            type=intent.type or enriched.type,
            link_to_focus=intent.link_to_focus,
            link_reason=intent.link_reason,
        )

    def _page_kind(self, name: str) -> str:
        """What a page asked for with no kind is about; a topic unless the model is sure."""
        data = self._ask(PAGE_KIND_PROMPT, name, PAGE_KIND_SCHEMA)
        kind = (data or {}).get("kind")
        return kind if kind in ("person", "place", "project") else "topic"

    def _answer(self, text: str, question: str) -> InterviewAnswer | None:
        """The answer to the question, read as a memory; None if the model says it isn't one."""
        data = self._ask(ANSWERS_PROMPT, f"Question: {question}\nThey said: {text}", ANSWERS_SCHEMA)
        if data is None:
            return InterviewAnswer(Remember(text, when=find_when(text)))
        if data.get("answers") is False:
            return None
        return InterviewAnswer(_remember(text, data))

    def _classify(self, text: str) -> Intent:
        data = self._ask(PARSE_PROMPT, text, PARSE_SCHEMA)
        if data is None:
            return Unknown(text)
        kind = data.get("intent")
        if kind == "remember":
            return _remember(text, data)
        if kind == "recall":
            return Recall(question=text)
        if kind == "open":
            return Open(text)
        if kind in CONTROL_INTENTS:  # linking and undoing only ever on a rule's word
            return Unsupported(str(kind))
        return Unknown(text)
