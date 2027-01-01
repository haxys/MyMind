"""What kind of answer a question wants, for the kinds that reading the notes found can't give, such as a count.

Every kind is one entry in `KINDS`, so one call to the model tells them all apart. A language's phrase file says which
questions are worth that call (`asks: "true"`); in a language without one, every question is.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from .llm import LlmClient, LlmError
from .phrasebook import phrases_for
from .registry import said

EVENT_CHARS = 200  # enforced by the model server as it writes


class Asks(StrEnum):
    HOW_MANY = "how_many"
    WHEN_LAST = "when_last"
    OPEN_TASKS = "open_tasks"


KINDS = {
    Asks.HOW_MANY: "the answer is found by counting the notes about it: how many times or how often something "
    "happened, or how many things they did, read, saw or had",
    Asks.WHEN_LAST: "the answer is the day something last happened. A question about anything else of that last time, "
    "such as what someone was doing then, is other",
    Asks.OPEN_TASKS: "it asks for the things they still have to do, or said or promised they would do and haven't yet, "
    "in general or for someone. Whether one certain thing was done is other",
}
OTHER = "other"


@dataclass(frozen=True)
class Asked:
    asks: Asks
    event: str  # what is counted or looked for, as if it happened once: "I went climbing with Theo"; "": not said
    when: str | None  # the question's time phrase, as said


SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "asks": {"type": "string", "enum": [*Asks, OTHER]},
        "event": {"type": "string", "maxLength": EVENT_CHARS},
        "when": {"type": ["string", "null"]},
    },
    "required": ["asks", "event", "when"],
}
PROMPT = f"""You read a question someone asks about their own notes, each written about one thing that happened.
- asks is one of:
{chr(10).join(f"  - {kind}: {means}." for kind, means in KINDS.items())}
  - {OTHER}: anything else, such as a number that one note would state: a dose, a price, an age, a size, how many people
    came, or when something is due or begins.
- event: one of the things asked about, as a whole sentence in the past, the way the person would say that it happened:
  "How many times did I play tennis with Uma this spring?" becomes "I played tennis with Uma", and "How many concerts
  have I been to?" becomes "I went to a concert". Never only the topic ("concerts"). Keep the names, places and kind
  of thing, and leave out the time.
  "" for {Asks.OPEN_TASKS} and {OTHER}.
- when: the time phrase exactly as said ("this year", "since ..."), or null. "Last" on its own isn't one.
Write event in the language of the question.
Reply with JSON only."""


def asked_for(llm: LlmClient, question: str, language: str) -> Asked | None:
    """What `question` wants, if it's one of `KINDS`; None if it's any other question, or the model didn't say."""
    if phrases_for(language).may_ask(question) is False:
        return None
    try:
        data = llm.complete_json(PROMPT, f"Question: {question}", SCHEMA)
    except LlmError:
        return None  # the model is asked again to answer, and that says it isn't there
    event, when = data.get("event"), data.get("when")
    if data.get("asks") not in [*Asks] or not isinstance(event, str):
        return None
    if "..." in event or "…" in event:  # left out what it's about: the question says more
        event = ""
    when = when.strip() if isinstance(when, str) else ""
    return Asked(Asks(data["asks"]), event.strip(), when if when and said(when, question) else None)
