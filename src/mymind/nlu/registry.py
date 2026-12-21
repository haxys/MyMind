"""Every intent MyMind understands, declared once (design §8.1).

The model's menu, its prompt and its JSON schema are built from these entries, so a new command is one entry here
(and its handler); a phrase for it in a language's phrase file is optional. Plain values and functions, no I/O.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from .intents import (
    AddPage,
    Back,
    Confirm,
    Delete,
    Fix,
    Follow,
    IAm,
    Intent,
    Link,
    NotAnAnswer,
    Open,
    Recall,
    Remember,
    Rename,
    Skip,
    StartInterview,
    StopInterview,
    Undo,
    Unknown,
    Wrong,
)

PAGE_KINDS = ("person", "place", "project", "topic")


@dataclass(frozen=True)
class Situation:
    """What is waiting when something is said: it decides which intents can apply."""

    confirming: bool = False  # a yes-or-no question
    interviewing: bool = False  # an interview question


NOTHING_WAITING = Situation()


@dataclass(frozen=True)
class Slot:
    name: str
    description: str
    said: bool = True  # kept only if it was actually said (small models invent names)
    choices: tuple[str, ...] = ()


Slots = Mapping[str, str | None]


@dataclass(frozen=True)
class IntentSpec:
    name: str
    description: str
    # (what was said, its slots) -> the intent, or None if the slots don't make one. The model's memories are built
    # by the parser instead: their details are checked against what was said.
    build: Callable[[str, Slots], Intent | None]
    slots: tuple[Slot, ...] = ()
    changes: bool = False  # changes what's saved: on the model's word alone, it's confirmed first (§8.1). A link
    # isn't marked: it's always offered as a question
    applies: Callable[[Situation], bool] = lambda _s: True
    phrase_slots: tuple[str, ...] = ()  # slots only a phrase fills ("Idea: …" sets the type)

    @property
    def slot_names(self) -> tuple[str, ...]:
        return (*(s.name for s in self.slots), *self.phrase_slots)


TARGET = Slot("target", "what to open, follow, link to or delete, as said; null for the note being talked about")
TITLE = Slot("new_title", "the new title, as said")
NAME = Slot("name", "the name, as said")
KIND = Slot("kind", "what the page is about", said=False, choices=PAGE_KINDS)
WRONG = Slot("wrong", "the word on the card that was wrong, as said")
RIGHT = Slot("right", "what it should be, as said")
REASON = Slot("reason", "why, if they said why", said=False)


def _needs(*names: str) -> Callable[[Callable[..., Intent]], Callable[[str, Slots], Intent | None]]:
    """A builder that gives up (None) unless every named slot was filled."""

    def wrap(make: Callable[..., Intent]) -> Callable[[str, Slots], Intent | None]:
        def build(_text: str, slots: Slots) -> Intent | None:
            values = [slots.get(n) for n in names]
            return make(*values) if all(values) else None

        return build

    return wrap


def _const(intent: Intent) -> Callable[[str, Slots], Intent]:
    return lambda _text, _slots: intent


def _remember(text: str, slots: Slots) -> Intent:
    return Remember(
        text=slots.get("text") or text,
        type=slots.get("type"),
        link_to_focus=bool(slots.get("link_to_focus")),
        link_reason=slots.get("link_reason"),
    )


def _page(_text: str, slots: Slots) -> Intent | None:
    """A page; its kind None (decided later) if not given. "…, that's me": your own person page."""
    name, kind = slots.get("name"), slots.get("kind")
    if not name:
        return None
    if slots.get("me"):
        return AddPage(name, "person", me=True)
    return AddPage(name, kind if kind in PAGE_KINDS else None)


def _link(_text: str, slots: Slots) -> Intent | None:
    target = slots.get("target")
    return Link(target, slots.get("reason")) if target else None


_THIS = re.compile(r"(?:this|that|it)(?:\s+(?:one|card|note|page|entry))?", re.IGNORECASE)


def _delete(_text: str, slots: Slots) -> Intent:
    """ "Delete this", "delete that card": the one being talked about (no target)."""
    target = slots.get("target")
    return Delete(None if not target or _THIS.fullmatch(target) else target)


def _in_interview(s: Situation) -> bool:
    return s.interviewing


REGISTRY: tuple[IntentSpec, ...] = (
    IntentSpec("remember", "they are telling something to keep (an event, thought, fact, plan, recommendation)",
               _remember, phrase_slots=("text", "type", "link_to_focus", "link_reason")),
    IntentSpec("recall", "they are asking about something from the past", lambda text, _s: Recall(question=text)),
    IntentSpec("open", "they ask to show or open a person, place, topic or note",
               lambda text, s: Open(s.get("target") or text), (TARGET,)),
    IntentSpec("follow", "they ask to go to something linked from the note being talked about",
               _needs("target")(Follow), (TARGET,)),
    IntentSpec("back", "they ask to go back to the note before", _const(Back())),
    IntentSpec("link", "they connect the note being talked about to another thing",
               _link, (TARGET, REASON)),
    IntentSpec("delete", "they ask to delete, remove or erase a note or page (the one talked about, or one named)",
               _delete, (TARGET,)),  # always asked about first, like a link
    IntentSpec("undo", "they want to undo the last change", _const(Undo()), changes=True),
    IntentSpec("rename", "they give the note being talked about a new title", _needs("new_title")(Rename), (TITLE,),
               changes=True),
    IntentSpec("fix", "they say a word on the note being talked about was wrong, and what it should be",
               _needs("wrong", "right")(Fix), (WRONG, RIGHT), changes=True),
    IntentSpec("wrong", "they say what was just saved is wrong and should be taken back", _const(Wrong()),
               changes=True),
    IntentSpec("add_page", "they ask for a new page about a person, place, project or topic", _page, (NAME, KIND),
               phrase_slots=("me",)),
    IntentSpec("i_am", "they tell their own name", _needs("name")(IAm), (NAME,)),
    IntentSpec("start_interview", "they ask to be asked questions about their life", _const(StartInterview()),
               applies=lambda s: not s.interviewing),
    IntentSpec("skip", "they want a different question", _const(Skip()), applies=_in_interview),
    IntentSpec("stop_interview", "they want the questions to stop", _const(StopInterview()), applies=_in_interview),
    IntentSpec("not_an_answer", "they say what they said before was not an answer to the question",
               _const(NotAnAnswer()), applies=_in_interview),
    IntentSpec("agree", "they agree to the question just asked", _const(Confirm(yes=True)),
               applies=lambda s: s.confirming),
    IntentSpec("decline", "they decline the question just asked", _const(Confirm(yes=False)),
               applies=lambda s: s.confirming),
    IntentSpec("other", "anything else", lambda text, _s: Unknown(text)),
)  # fmt: skip

SPECS = {spec.name: spec for spec in REGISTRY}


def offered(situation: Situation) -> tuple[IntentSpec, ...]:
    return tuple(spec for spec in REGISTRY if spec.applies(situation))


def said(phrase: str, text: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(phrase)}", text, re.IGNORECASE) is not None


def slots_of(spec: IntentSpec, text: str, data: Mapping[str, Any]) -> dict[str, str | None]:
    """The spec's slots from the model's reply, each dropped if it is empty, not a choice, or (where it must be)
    not something that was said."""
    out: dict[str, str | None] = {}
    for slot in spec.slots:
        value = data.get(slot.name)
        value = value.strip().rstrip(".").strip() if isinstance(value, str) else None
        if not value or (slot.said and not said(value, text)) or (slot.choices and value not in slot.choices):
            value = None
        out[slot.name] = value
    return out


def schema_and_menu(situation: Situation, details: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    """The JSON schema and the prompt's list of intents (with their slots) for what can apply right now.
    `details`: the fields a memory also fills in."""
    specs = offered(situation)
    slots = {slot.name: slot for spec in specs for slot in spec.slots}
    fields: dict[str, Any] = {"intent": {"type": "string", "enum": [s.name for s in specs]}, **details}
    for name, slot in slots.items():
        fields.setdefault(
            name, {"type": ["string", "null"], **({"enum": [*slot.choices, None]} if slot.choices else {})}
        )
    menu = "\n".join(f"- {spec.name}: {spec.description}." for spec in specs)
    if extra := [s for s in slots.values() if s.name not in details]:
        menu += "\nFor those that need them, also give (null otherwise):\n" + "\n".join(
            f"- {s.name}: {s.description}" + (f", one of {', '.join(s.choices)}" if s.choices else "") + "."
            for s in extra
        )
    return {"type": "object", "properties": fields, "required": list(fields)}, menu
