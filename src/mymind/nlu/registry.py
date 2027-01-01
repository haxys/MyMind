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
    Confirm,
    Delete,
    Intent,
    KeepQuiet,
    Recall,
    Remember,
    Replay,
    Skip,
    StartInterview,
    StopInterview,
    Undo,
    Unknown,
    Wrong,
)


@dataclass(frozen=True)
class Situation:
    """What is waiting when something is said: it decides which intents can apply."""

    confirming: bool = False  # a yes-or-no question
    interviewing: bool = False  # an interview question
    replaying: bool = False  # the next note of a replay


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


TARGET = Slot("target", "the note or page meant, as named")


def _const(intent: Intent) -> Callable[[str, Slots], Intent]:
    return lambda _text, _slots: intent


def _remember(text: str, slots: Slots) -> Intent:
    return Remember(
        text=slots.get("text") or text,
        type=slots.get("type"),
        link_to_focus=bool(slots.get("link_to_focus")),
        link_reason=slots.get("link_reason"),
    )


_THIS = re.compile(r"(?:this|that|it)(?:\s+(?:one|card|note|page|entry))?", re.IGNORECASE)


def _delete(_text: str, slots: Slots) -> Intent:
    """ "Delete this", "delete that card": no name (MyMind asks for one)."""
    target = slots.get("target")
    return Delete(None if not target or _THIS.fullmatch(target) else target)


def _keep_quiet(_text: str, slots: Slots) -> Intent:
    target = slots.get("target")
    return KeepQuiet(None if not target or _THIS.fullmatch(target) else target)


_BEFORE = re.compile(r"this|that|it|there|then|him|her|them", re.IGNORECASE)


def _replay(_text: str, slots: Slots) -> Intent:
    """ "What did I think of it at the time?": no subject (it's what was asked about just before)."""
    subject = slots.get("subject")
    return Replay(None if not subject or _BEFORE.fullmatch(subject) else subject, slots.get("thought"))


def _goes_on(s: Situation) -> bool:
    """Something with a next one: an interview or a replay."""
    return s.interviewing or s.replaying


def _yes_or_no(s: Situation) -> bool:
    return s.confirming or s.replaying


def _nothing_asked(s: Situation) -> bool:
    """While a yes or no waits, the model isn't offered changes: "better leave it" was read as delete and as undo."""
    return not s.confirming


REGISTRY: tuple[IntentSpec, ...] = (
    IntentSpec("remember", "they tell something to keep: an event, thought, fact, plan or recommendation, or something "
               "about themselves (their name, work, likes)",
               _remember, phrase_slots=("text", "type", "link_to_focus", "link_reason")),
    IntentSpec("recall", "they ask a question, or ask to be told about someone or something (\"tell me about...\")",
               lambda text, _s: Recall(question=text), phrase_slots=("asks",)),
    IntentSpec("delete", "they ask to delete a note or page and say which (\"delete the note about the boiler\")",
               _delete, (TARGET,), applies=_nothing_asked),  # always asked about first, like a link
    IntentSpec("replay", "they ask to hear old memories again as they told them, to relive a time, a place or someone "
               "(\"take me back to the summer we met\")", _replay,
               (Slot("subject", "who, where, when or what the memories to hear again are about, as said"),),
               applies=_nothing_asked, phrase_slots=("thought",)),
    IntentSpec("keep_quiet", "they don't want to be reminded of something again (\"don't bring that up\")",
               _keep_quiet, (TARGET,), changes=True, applies=_nothing_asked),
    IntentSpec("undo", "they plainly ask to undo or take back what they just did (\"undo that\", \"scrap that\")",
               _const(Undo()), changes=True, applies=_nothing_asked),
    IntentSpec("wrong", "they say that what MyMind just said or did is wrong (\"that's not right\")",
               _const(Wrong()), changes=True, applies=_nothing_asked),
    IntentSpec("start_interview", "they ask MyMind to ask them questions (\"ask me something\", \"interview me\")",
               _const(StartInterview()), applies=lambda s: not (s.interviewing or s.confirming)),
    IntentSpec("skip", "they want to skip this one (\"next\", \"a different one\")", _const(Skip()),
               applies=_goes_on),
    IntentSpec("stop_interview", "they want this to stop", _const(StopInterview()), applies=_goes_on),
    IntentSpec("agree", "they say yes to the question just asked, in any words (\"sure\", \"sounds good\")",
               _const(Confirm(yes=True)), applies=_yes_or_no),
    IntentSpec("decline", "they say no to the question just asked, or would rather not (\"better not\", \"leave it\")",
               _const(Confirm(yes=False)), applies=_yes_or_no),
    IntentSpec("other", "anything else, such as filler or hesitation (\"um, wait\")", lambda text, _s: Unknown(text)),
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
