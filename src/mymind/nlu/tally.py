"""The model's part in counting ("How many times did I go climbing with Theo this year?").

A small model given a page of notes miscounts them, but it's nearly always right about a single one. So it is asked
whether each note is one of those counted; the adding up is left to code (`counting.py`).
"""

from __future__ import annotations

from typing import Any

from .answer import NAMED, UNNAMED, Note
from .llm import LlmClient, LlmError

HAPPENED_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"happened": {"type": "boolean"}},
    "required": ["happened"],
}
HAPPENED_PROMPT = """{who} You check whether one of your notes is about a time that a certain thing happened.
- happened: true if the note tells of a time it did happen, in any words. The note's title, people, places and tags
  count as much as its text, and it may be only part of what the note is about.
- False if it was called off, missed, only planned, wished for or meant to be done, if it happened to someone else or
  with someone else, or if the note is only about the same subject.
Reply with JSON only."""


def happened(  # noqa: PLR0913, PLR0917 - what is sought, and the note it is checked against
    llm: LlmClient, event: str, note: Note, details: str, name: str | None, only_when: str | None = None
) -> bool:
    """Whether `note` is a time that `event` happened. `details`: who, where and its tags; `only_when`: a time phrase
    that code couldn't turn into days. Raises LlmError if the model doesn't say: a count that leaves a note out would be
    wrong without a word."""
    period = f"\nOnly if it was: {only_when}" if only_when else ""
    prompt = f"The thing: {event}{period}\n\nThe note:\n{note.when}\ntitle: {note.title}\n{details}{note.text}"
    who = NAMED.format(name=name) if name else UNNAMED
    yes = llm.complete_json(HAPPENED_PROMPT.format(who=who), prompt, HAPPENED_SCHEMA).get("happened")
    if not isinstance(yes, bool):
        raise LlmError("no yes or no about a note")
    return yes
