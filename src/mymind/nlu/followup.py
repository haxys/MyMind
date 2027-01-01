"""Understanding a question that only makes sense after the one before it ("And who was with me?").

The model writes it out in full, so that it is searched for and answered like any other. Whether it leans on the one
before is the model's to say too: in any language, and without a list of words that point back.
"""

from __future__ import annotations

import logging
from typing import Any

from .llm import LlmClient, LlmError

log = logging.getLogger(__name__)

QUESTION_CHARS = 300  # enforced by the model server as it writes

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "follows": {"type": "boolean"},
        "question": {"type": "string", "maxLength": QUESTION_CHARS},
    },
    "required": ["follows", "question"],
}

PROMPT = """A person asked their own notes a question and got an answer. Now they ask another. You say whether the new
question can only be understood from the one before, and if so, write it out in full.
- follows: true if the new question leaves something out, or points back to something, that was asked or answered
  before: "And who else was there?", "When was that?", "What about last year?", "Where did she go?". False if it says
  by itself what it asks about, even if that is the same subject.
- question: if follows is true, the new question written so that someone who didn't hear the one before understands
  it, naming who, what, where or when it points back to. Use only what was asked, what was answered and what they say
  now: add nothing else. Keep the new question's own words, times and "I", "me" and "my" where you can. If follows is
  false, question is "".
- Write it in the language of the new question.
Reply with JSON only."""


def in_full(llm: LlmClient, question: str, asked: str, answered: str) -> str | None:
    """`question` so that it can be understood by itself, if it can't be without the one before it (`asked`, and what
    was `answered`); None if it can, or if the model didn't say."""
    try:
        data = llm.complete_json(PROMPT, f"Asked before: {asked}\nAnswer: {answered}\nAsked now: {question}", SCHEMA)
    except LlmError as e:
        log.warning("a question was taken by itself: %s", e)
        return None
    written = data.get("question")
    if data.get("follows") is not True or not isinstance(written, str):
        return None
    return " ".join(written.split()) or None
