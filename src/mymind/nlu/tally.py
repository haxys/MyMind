"""The model's part in counting ("How many times did I go climbing with Theo this year?").

A small model given a page of notes miscounts them, but it's nearly always right about a single one. So it is asked
whether each note is one of those counted; the adding up is left to code (`counting.py`).
"""

from __future__ import annotations

from typing import Any

from .answer import NAMED, UNNAMED, Note
from .llm import LlmClient, LlmError

ABOUT_CHARS = 120  # enforced by the model server as it writes

# `about` comes first, so that the model has said what the note tells before it compares that with what is counted:
# asked only for a yes or no, it says yes to notes about something else altogether.
COUNTS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"about": {"type": "string", "maxLength": ABOUT_CHARS}, "counts": {"type": "boolean"}},
    "required": ["about", "counts"],
}
COUNTS_PROMPT = """{who} You are counting one certain thing in your notes, and check one note: is it one of them?
- about: what the note tells, in at most ten words.
- counts: true only if that is the thing being counted, and it really took place. Other words for it are fine, and the
  note's title, people, places and tags say what it is as much as its text does.
  False if the note tells of anything else, however true it is. False if the thing was called off, missed, only planned
  or wished for, done by or with other people than the thing says, or only mentioned.
Most notes are about something else. Examples, counting "I played tennis with Uma":
- "Uma and I managed two sets before the rain." with the tag tennis: counts is true.
- "Baked a lemon cake.": counts is false, it's something else.
- "Uma rang about the tennis club fees.": counts is false, nobody played.
- "Uma had to cancel our tennis.": counts is false, it was called off.
- "Played tennis with Pavel.": counts is false, it wasn't with Uma.
Reply with JSON only."""


def happened(  # noqa: PLR0913, PLR0917 - what is counted, and the note it is checked against
    llm: LlmClient, event: str, note: Note, details: str, name: str | None, only_when: str | None = None
) -> bool:
    """Whether `note` is a time that `event` happened. `details`: who, where and its tags; `only_when`: a time phrase
    that code couldn't turn into days. Raises LlmError if the model doesn't say: a count that leaves a note out would be
    wrong without a word."""
    period = f", only if it was: {only_when}" if only_when else ""
    counting = f"Counting: {event}{period}"
    prompt = f"{counting}\n\nThe note:\n{note.when}\ntitle: {note.title}\n{details}{note.text}"
    who = NAMED.format(name=name) if name else UNNAMED
    yes = llm.complete_json(COUNTS_PROMPT.format(who=who), prompt, COUNTS_SCHEMA).get("counts")
    if not isinstance(yes, bool):
        raise LlmError("no yes or no about a note")
    return yes
