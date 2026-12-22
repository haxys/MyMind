"""The model writes an interview question about one note: what the note doesn't say yet (design §14, item 9)."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from babel import Locale, UnknownLocaleError
from rapidfuzz import fuzz

from ..core.markdown import unlink
from ..core.passages import excerpt
from .llm import LlmClient, LlmError

log = logging.getLogger(__name__)

QUESTION_CHARS = 200  # enforced by the model server as it writes
QUESTION_WORDS = 25  # a spoken question longer than this is rambling
# The whole prompt stays under about 2,500 tokens: model servers may drop what doesn't fit in 4,000, without a word.
NOTE_CHARS = 3000
RELATED = 10  # linked notes shown with it
RELATED_CHARS = 300  # of each
SAME_QUESTION = 85  # out of 100: questions this alike, naming the same people and places, ask the same thing

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"question": {"type": "string", "maxLength": QUESTION_CHARS}},
    "required": ["question"],
}

QUESTION_PROMPT = """You help a person add to their personal notes by asking them one question, spoken aloud.
You get one of their notes, what the notes linked to it say, and what they've said so far about it today.
- Ask about something that neither the note nor the linked notes say yet and they'd want to remember: what
  happened, who was there, how it felt, why it mattered, what came of it. One short, open question,
  spoken to them ("you", "your").
- Build on their last answer when there is one, without asking what they already said.
- Questions written in the notes have been answered: never ask one again, even in other words.
- Use only names and details that appear in the note, the linked notes or their answers. Never assume a detail
  they haven't given (don't ask "how was the snorkeling?" if no one mentioned snorkeling).
- One question only, no preamble, no note numbers, no brackets.
- If there is nothing more worth asking about this note, question is "".
- Write the question in {language}.
Reply with JSON only."""


@dataclass(frozen=True)
class Linked:
    """A note linked to the one asked about; a name with no page has no text."""

    title: str
    text: str = ""


@dataclass(frozen=True)
class Topic:
    """A note as the model sees it, to ask about."""

    title: str
    kind: str  # its type: "event", "place", "person"…
    text: str
    related: tuple[Linked, ...] = ()  # the most telling first
    asked: tuple[str, ...] = ()  # questions already answered, on it or on a note linked to it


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
        if not _askable(question) or any(_same_question(question, q) for q in (*topic.asked, *(q for q, _ in said))):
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


def _same_question(a: str, b: str) -> bool:
    """The same question, give or take a word; "How did you meet Ana?" and "How did you meet Dan?" are not."""
    return _names(a) == _names(b) and fuzz.token_sort_ratio(a.casefold(), b.casefold()) >= SAME_QUESTION


def _names(question: str) -> set[str]:
    return {w for w in re.findall(r"\w+", question)[1:] if w[:1].isupper()}


def _prompt(topic: Topic, said: Sequence[tuple[str, str]]) -> str:
    lines = [
        f"title: {topic.title}",
        f"kind: {topic.kind}",
        f"note: {excerpt(topic.text, topic.title, NOTE_CHARS) or '(empty)'}",
    ]
    for linked in topic.related[:RELATED]:
        text = " ".join(excerpt(linked.text, topic.title, RELATED_CHARS).split())
        lines.append(f"linked note: {linked.title}{f': {text}' if text else ''}")
    for question, answer in said:
        lines += [f"you asked: {question}", f"they said: {answer}"]
    return "\n".join(lines)


def _language_name(language: str) -> str:
    try:
        return Locale.parse(language).english_name or language
    except (UnknownLocaleError, ValueError):
        return language
