"""Utterance -> intent. The language's phrase file first (instant); otherwise the model chooses from every intent
that can apply now (design §8.1). The model also fills in a memory's details.

Without a model (not installed, not running, or failing) phrases still work: that's degradation tier 0 (design §12).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from ..core.card import CARD_TYPES
from ..core.passages import terms
from .intents import Guessed, Intent, InterviewAnswer, KeepQuiet, Recall, Remember, Undo, Unknown, Wrong
from .llm import LlmClient, LlmError
from .phrasebook import PhraseBook, phrases_for
from .registry import SPECS, Situation, said, schema_and_menu, slots_of
from .when import find_when

log = logging.getLogger(__name__)

_STRINGS = {"type": "array", "items": {"type": "string"}}
_FIELDS: dict[str, Any] = {
    "title": {"type": "string"},
    "type": {"type": "string", "enum": list(CARD_TYPES)},
    "when": {"type": ["string", "null"]},
    "people": _STRINGS,
    "places": _STRINGS,
    "events": _STRINGS,
    "tags": _STRINGS,
    "about_me": {"type": "boolean"},
}
ENRICH_SCHEMA: dict[str, Any] = {"type": "object", "properties": _FIELDS, "required": list(_FIELDS)}

TITLE_WORDS = 8

_DETAILS = f"""For a memory, also give:
- title: a short name for it, not the whole sentence: at most {TITLE_WORDS} words, in the speaker's terms, no final
  full stop. A task's names what is to be done ("Call my sister").
- type: one of event, thought, fact, quote, recommendation, idea, task. A task is something they still have to do, or
  said or promised they would do, for themselves or for someone else ("I told my sister I'd call her"). Something
  they have done is an event.
- when: the time phrase exactly as said ("the other day", "last Tuesday"), or null; for a task, when it is due. Do not
  compute dates.
- people, places, events: every proper noun they said that names a person, a place or an event, exactly as said
  ("Annabel", "Grandma Rose", "Mom"; "Lake Tahoe"; "Burning Man"). A pronoun ("I", "me", "she"), a thing ("the TV",
  "my phone") or a general word ("my sister", "the store", "home", "dinner") is not a name: leave it out. Titles of
  books, films and shows are not events. Never invent any. Most lists are empty.
- tags: up to 3 short lowercase topic words.
- about_me: true if it tells something lasting about the speaker themselves: their name, family, work, likes,
  health or history ("I'm allergic to cats", "my name is Sam", "I work as a nurse"). False for events, plans and
  things about other people.
Write the title and tags in the language they spoke."""


def parse_prompt(menu: str) -> str:
    return f"""You read one thing a person said to their personal memory assistant and classify it.
intent is one of:
{menu}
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

ENRICH_PROMPT = f"""You read one memory a person asked their memory assistant to keep.
{_DETAILS}
Reply with JSON only."""


TITLE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"title": {"type": "string"}},
    "required": ["title"],
}
TITLE_PROMPT = f"""You shorten the title of a note to at most {TITLE_WORDS} words, keeping who or what it is about.
Leave out when, where and why, and words like "likes to". For example, "The cat likes to nap on my keyboard when I'm
trying to work" becomes "Cat naps on my keyboard". Use only what the title says, in its own language.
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


def _said_as_name(name: str, text: str) -> bool:
    """It was said, and written with a capital (where the script has them): "Burning Man", not "first date"."""
    found = re.search(rf"(?<!\w){re.escape(name)}", text, re.IGNORECASE)
    return found is not None and (found.group() != found.group().lower() or name.lower() == name.upper())


def _when(phrase: str | None, text: str, language: str) -> str | None:
    """The model's time phrase if it was actually said; otherwise whatever time phrase the words contain."""
    return phrase if phrase and said(phrase, text) else find_when(text, language)


def _remember(text: str, data: dict[str, Any], language: str) -> Remember:
    """The model's reading, kept only where it is grounded in what was said (small models invent dates and names)."""
    kind = data.get("type")
    return Remember(
        text=text,
        title=_text(data.get("title")),
        type=kind if kind in CARD_TYPES else None,
        when=_when(_text(data.get("when")), text, language),
        people=tuple(n for n in _names(data.get("people")) if said(n, text)),
        places=tuple(n for n in _names(data.get("places")) if said(n, text)),
        events=tuple(n for n in _names(data.get("events")) if _said_as_name(n, text)),
        tags=tuple(t.lower() for t in _names(data.get("tags")))[:3],
        about_me=data.get("about_me") is True,
    )


def _asked(text: str) -> Recall | None:
    """A question in any language, by its question mark: no phrase file or model is needed to tell."""
    return Recall(question=text) if text.rstrip().endswith(("?", "？", "؟")) else None


def _maybe_answer(intent: Intent, text: str) -> bool:
    """A phrase took it for a question, but it may be an answer that starts like one ("When we moved in, …")."""
    return isinstance(intent, Recall) and not text.rstrip().endswith("?")


class Parser:
    def __init__(self, llm: LlmClient | None, phrasebook: Callable[[str], PhraseBook] = phrases_for):
        """`phrasebook`: a language's phrases ("en")."""
        self.llm = llm
        self.phrasebook = phrasebook

    def parse(
        self,
        text: str,
        answering: str | None = None,
        *,
        confirming: bool = False,
        replaying: bool = False,
        language: str = "en",
    ) -> Intent:
        """`answering`: the interview question waiting for an answer, if any. What no phrase recognises is then
        the answer, unless the model says it isn't. `confirming`: a yes-or-no question is waiting.
        `replaying`: so is the next note of a replay."""
        situation = Situation(confirming=confirming, interviewing=answering is not None, replaying=replaying)
        intent = self.phrasebook(language).match(text, situation) or _asked(text)
        if answering and (intent is None or _maybe_answer(intent, text)):
            intent = self._answer(text, answering, language) or intent
        if intent is None:
            intent = self._classify(text, situation, language)  # a memory comes back with its details filled in
        elif isinstance(intent, Remember):
            intent = self._enrich(intent, language)
        if isinstance(intent, Remember):
            return replace(intent, title=self._short(intent.title))
        if isinstance(intent, Recall):  # names and times in a question are matched in code, not by the model
            return replace(intent, when=find_when(intent.question, language))
        return intent

    def _ask(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any] | None:
        if self.llm is None:
            return None
        try:
            return self.llm.complete_json(system, user, schema)
        except LlmError as e:
            log.warning("model unavailable, using phrases only: %s", e)
            return None

    def _short(self, title: str | None) -> str | None:
        """A title that came back too long, shortened by the model; as it was if that doesn't help."""
        if title is None or len(title.split()) <= TITLE_WORDS:
            return title
        shorter = _text((self._ask(TITLE_PROMPT, title, TITLE_SCHEMA) or {}).get("title"))
        if shorter is None or len(shorter.split()) >= len(title.split()) or not terms(shorter) & terms(title):
            return title  # (a title with none of its words is made up)
        return shorter

    def _enrich(self, intent: Remember, language: str) -> Remember:
        data = self._ask(ENRICH_PROMPT, intent.text, ENRICH_SCHEMA)
        if data is None:
            return replace(intent, when=find_when(intent.text, language))
        enriched = _remember(intent.text, data, language)
        return replace(  # a phrase's certainty beats the model's guess
            enriched,
            type=intent.type or enriched.type,
            link_to_focus=intent.link_to_focus,
            link_reason=intent.link_reason,
        )

    def _answer(self, text: str, question: str, language: str) -> InterviewAnswer | None:
        """The answer to the question, read as a memory; None if the model says it isn't one."""
        data = self._ask(ANSWERS_PROMPT, f"Question: {question}\nThey said: {text}", ANSWERS_SCHEMA)
        if data is None:
            return InterviewAnswer(Remember(text, when=find_when(text, language)))
        if data.get("answers") is False:
            return None
        return InterviewAnswer(_remember(text, data, language))

    def _classify(self, text: str, situation: Situation, language: str) -> Intent:
        schema, menu = schema_and_menu(situation, _FIELDS)
        data = self._ask(parse_prompt(menu), text, schema)
        spec = SPECS.get(str((data or {}).get("intent")))
        if data is None or spec is None or spec.name not in schema["properties"]["intent"]["enum"]:
            return Unknown(text)
        if spec.name == "remember":
            return _remember(text, data, language)
        intent = spec.build(text, slots_of(spec, text, data))
        if intent is None:
            return Unknown(text)
        if isinstance(intent, Undo | Wrong | KeepQuiet):  # changing what's saved on the model's word: ask first
            return Guessed(intent)
        return intent
