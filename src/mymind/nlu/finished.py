"""Telling whether something just said means that a thing to do is now done ("I fixed Mom's porch light")."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from .llm import LlmClient, LlmError

log = logging.getLogger(__name__)

SCHEMA: dict[str, Any] = {"type": "object", "properties": {"done": {"type": "integer"}}, "required": ["done"]}

PROMPT = """You get a numbered list of things a person still has to do, and something they just told you. Does it mean
that one of those things is now done?
- done: the number of the one they have done, or 0 if none.
- It is done only if they say they did it, or that it happened. Planning it, starting it, being asked about it, or doing
  something else with the same person, place or thing isn't doing it: then done is 0.
Reply with JSON only."""


def which_is_done(llm: LlmClient, said: str, to_do: Sequence[str]) -> int | None:
    """The position in `to_do` of what `said` says was done; None if it's none of them, or the model didn't say."""
    listed = "\n".join(f"{n}. {task}" for n, task in enumerate(to_do, 1))
    try:
        number = llm.complete_json(PROMPT, f"Still to do:\n{listed}\n\nThey said: {said}", SCHEMA).get("done")
    except LlmError as e:
        log.warning("not checked against what is still to do: %s", e)
        return None
    return number - 1 if isinstance(number, int) and 1 <= number <= len(to_do) else None
