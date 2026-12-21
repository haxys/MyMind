"""The model writes an interview question about one note: what the note doesn't say yet (design §14, item 9)."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from babel import Locale, UnknownLocaleError

from ..core.markdown import unlink
from .llm import LlmClient, LlmError

log = logging.getLogger(__name__)

QUESTION_CHARS = 200  # enforced by the model server as it writes
QUESTION_WORDS = 25  # a spoken question longer than this is rambling
NOTE_CHARS = 1200
RELATED = 8  # titles of linked notes shown with it

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"question": {"type": "string", "maxLength": QUESTION_CHARS}},
    "required": ["question"],
}

QUESTION_PROMPT = """You help a person add to their personal notes by asking them one question, spoken aloud.
You get one of their notes, the titles of notes linked to it, and what they've said so far about it today.
- Ask about something the note doesn't say yet and they'd want to remember: what happened, who was there, how it
  felt, why it mattered, what came of it. One short, open question, spoken to them ("you", "your").
- Build on their last answer when there is one, without asking what they already said.
- Use only names and details that appear in the note, the linked titles or their answers. Never assume a detail
  they haven't given (don't ask "how was the snorkeling?" if no one mentioned snorkeling).
- One question only, no preamble, no note numbers, no brackets.
- If there is nothing more worth asking about this note, question is "".
- Write the question in {language}.
Reply with JSON only."""


@dataclass(frozen=True)
class Topic:
    """A note as the model sees it, to ask about."""

    title: str
    kind: str  # its type: "event", "place", "person"…
    text: str
    related: tuple[str, ...] = ()


class QuestionWriter:
    def __init__(self, llm: LlmClient, temperature: float = 0.0):
        """`temperature`: how freely the question is worded."""
        self.llm = llm
        self.temperature = temperature

    def write(self, topic: Topic, said: Sequence[tuple[str, str]] = (), language: str = "en") -> str | None:
        """A question about `topic`, given the questions asked about it and the answers heard (`said`); None if
        the model had nothing to ask, didn't reply, or wrote something that can't be asked."""
        system = QUESTION_PROMPT.format(language=_language_name(language))
        try:
            data = self.llm.complete_json(system, _prompt(topic, said), SCHEMA, self.temperature)
        except LlmError as e:
            log.warning("no interview question from the model: %s", e)
            return None
        question = data.get("question")
        if not isinstance(question, str):
            log.warning("the model's interview question was unusable: %r", data)
            return None
        question = " ".join(unlink(question).split())
        if not question:
            return None
        if not _askable(question) or any(question.casefold() == q.casefold() for q, _ in said):
            log.warning("the model's interview question can't be asked: %r", question)
            return None
        return question


def _askable(question: str) -> bool:
    """One spoken question: ends with a question mark, no other sentence before it, not rambling, no note number."""
    if not question.endswith(("?", "？")) or len(question.split()) > QUESTION_WORDS:
        return False
    if re.search(r"\[\d+\]", question):
        return False
    return not re.search(r"[.!?？]\s+\S", question[:-1])


def _prompt(topic: Topic, said: Sequence[tuple[str, str]]) -> str:
    lines = [f"title: {topic.title}", f"kind: {topic.kind}", f"note: {topic.text[:NOTE_CHARS] or '(empty)'}"]
    if topic.related:
        lines.append(f"linked: {'; '.join(topic.related[:RELATED])}")
    for question, answer in said:
        lines += [f"you asked: {question}", f"they said: {answer}"]
    return "\n".join(lines)


def _language_name(language: str) -> str:
    try:
        return Locale.parse(language).english_name or language
    except (UnknownLocaleError, ValueError):
        return language
