"""The model writes an interview question about one note: what the note doesn't say yet (design §14, item 9)."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from babel import Locale, UnknownLocaleError
from rapidfuzz import fuzz

from ..core.card import EntityKind
from ..core.markdown import unlink
from ..core.passages import excerpt, passages, terms
from .llm import LlmClient, LlmError

log = logging.getLogger(__name__)

QUESTION_CHARS = 200  # enforced by the model server as it writes
QUESTION_WORDS = 25  # a spoken question longer than this is rambling
# The whole prompt stays under about 2,500 tokens: model servers may drop what doesn't fit in 4,000, without a word.
NOTE_CHARS = 3000
RELATED = 10  # linked notes shown with it
RELATED_CHARS = 300  # of each
SAME_QUESTION = 85  # out of 100: questions this alike, naming the same people and places, ask the same thing

SAME_REST = 80  # out of 100: how alike, word for word, once the subject's name is left out

ENTITY_KINDS = frozenset(k.value for k in EntityKind)

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"question": {"type": "string", "maxLength": QUESTION_CHARS}},
    "required": ["question"],
}

QUESTION_PROMPT = """You help a person add to their personal notes by asking them one question, spoken aloud.
You get the note to ask about, some background from notes linked to it, and what they've said so far about it today.
- Ask about the note's own subject, its title: the person, place, project, event or idea it is about. The background
  is only there so you don't ask what they've already said: never ask about someone or something else from it.
- If the note is about a person, ask about that person: what they are like, or have done with the one
  you're asking, not about anyone they know. If it's about a place, a project or anything else, ask about that. Say
  its name.
- Ask about something that neither the note nor the background says yet and they'd want to remember: what
  happened, who was there, how it felt, why it mattered, what came of it. One short, open question,
  spoken to them ("you", "your").
- Build on their last answer when there is one, without asking what they already said.
- Questions written in the notes have been answered: never ask one again, even in other words.
- Use only names and details that appear in the note, the background or their answers. Never assume a detail
  they haven't given (don't ask "how was the snorkeling?" if no one mentioned snorkeling).
- One question only, no preamble, no note numbers, no brackets.
{ending}- Write the question in {language}.
Reply with JSON only."""


# Only once something has been asked: a small model told this at the start takes the easy way out of a sparse note
NOTHING_MORE = '- If there is nothing more worth asking about this note, question is "".\n'

ABOUT_CHARS = 60
ABOUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "mainly_about": {"type": "string", "maxLength": ABOUT_CHARS},  # said first, so the verdict follows from it
        "about_subject": {"type": "boolean"},
    },
    "required": ["mainly_about", "about_subject"],
}

ABOUT_PROMPT = """You check a question that someone is about to be asked. Is this question about the subject?
- mainly_about: who or what its answer would mostly tell you about.
- about_subject: true only if that is the subject, or a part of it. Mentioning the subject isn't enough.
- Every question is put to the person being asked, so "What was it like for you?" isn't about them: name them only
  if the subject is the person being asked.
- "She", "it" or "there" is the subject, unless what was just said makes it someone or something else.
Examples:
subject: Alice (person). "How did meeting Bob through Alice change you?" -> Bob, false
subject: Alice (person). "What do you admire most about Alice?" -> Alice, true
subject: The lake house (place). "What does Bob do for a living?" -> Bob, false
subject: The lake house (place). "What did you and Bob do at the lake house?" -> time at the lake house, true
subject: Dinner with Bob (event). "What did you talk about?" -> the dinner, true
Reply with JSON only."""


@dataclass(frozen=True)
class Linked:
    """A note linked to the one asked about; a name with no page has no text."""

    title: str
    text: str = ""
    kind: str = ""


@dataclass(frozen=True)
class Topic:
    """A note as the model sees it, to ask about."""

    title: str
    kind: str  # its type: "event", "place", "person"…
    text: str
    related: tuple[Linked, ...] = ()  # the most telling first
    asked: tuple[str, ...] = ()  # questions already answered, on it or on a note linked to it
    you: bool = False  # it's the page about the person being asked


ATTEMPTS = 2  # a question that isn't about the subject, or was answered before, is written once more, told why


class QuestionWriter:
    def __init__(self, llm: LlmClient, temperature: float = 0.0):
        """`temperature`: how freely the question is worded."""
        self.llm = llm
        self.temperature = temperature

    def write(self, topic: Topic, said: Sequence[tuple[str, str]] = (), language: str = "en") -> str | None:
        """A question about `topic`, given the questions asked about it and the answers heard (`said`); None if
        the model had nothing to ask, didn't reply, or wrote something that can't be asked."""
        prompt = _prompt(topic, said)
        for _ in range(ATTEMPTS):
            question = self._written(prompt, language, opening=not said)
            if question is None:
                return None
            if (wrong := self._wrong_with(question, topic, said)) is None:
                return question
            log.warning("the model's interview question was sent back (%s): %r", wrong, question)
            prompt = f"{_prompt(topic, said)}\nNot this question: {question}\n{wrong}"
        return None

    def _wrong_with(self, question: str, topic: Topic, said: Sequence[tuple[str, str]]) -> str | None:
        """Why `question` won't do, as told to the model: it was answered before, or isn't about `topic`. None if it
        will, or if the model didn't say."""
        if any(_same_question(question, q) for q in (*topic.asked, *(q for q, _ in said))):
            return "They have already answered that. Ask something else."
        lines = [f"subject: {_subject(topic)} ({topic.kind})"]
        lines += [f"just asked: {q}\nthey said: {a}" for q, a in said[-1:]]
        try:
            data = self.llm.complete_json(ABOUT_PROMPT, "\n".join([*lines, f"question: {question}"]), ABOUT_SCHEMA)
        except LlmError as e:
            log.warning("an interview question wasn't checked: %s", e)
            return None
        about = str(data.get("mainly_about") or "")
        # A small model often names the subject itself, then says the question isn't about it: the name is right
        if data.get("about_subject") is not False or _is_subject(about, question, topic):
            return None
        return f"That is about {about or 'something else'}. Ask about {topic.title}."

    def _written(self, prompt: str, language: str, *, opening: bool) -> str | None:
        """What the model asks, if it can be asked aloud."""
        system = QUESTION_PROMPT.format(language=_language_name(language), ending="" if opening else NOTHING_MORE)
        try:
            data = self.llm.complete_json(system, prompt, SCHEMA, self.temperature)
        except LlmError as e:
            log.warning("no interview question from the model: %s", e)
            return None
        question = data.get("question")
        if not isinstance(question, str):
            log.warning("the model's interview question was unusable: %r", data)
            return None
        question = " ".join(unlink(question).split())
        if not question:
            if opening:
                log.warning("the model had nothing to ask")
            return None
        if not _askable(question):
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


def _is_subject(about: str, question: str, topic: Topic) -> bool:
    """What the model says `question` is about is the subject itself, give or take its kind ("Oregon (place)") and
    words left out. Part of a name is enough for a page ("Alice" for "Alice Reyes"). For a card, the question must
    also be about most of its title: "What does Bob do?" isn't about "Dinner with Bob"."""
    about = re.sub(r"\s*\([^)]*\)\s*$", "", about).strip()
    if about.casefold() in (topic.title.casefold(), _subject(topic).casefold()):
        return True
    named, title = terms(about), terms(topic.title)
    if not named or not named <= title:
        return False
    return topic.kind in ENTITY_KINDS or len(title & (named | terms(question))) > len(title) / 2


def _subject(topic: Topic) -> str:
    """The subject as the model is told it when it checks a question."""
    return "the person being asked" if topic.you else topic.title


def _same_question(a: str, b: str) -> bool:
    """The same question, give or take a word; "How did you meet Ana?" and "How did you meet Dan?" are not."""
    return _names(a) == _names(b) and fuzz.token_sort_ratio(a.casefold(), b.casefold()) >= SAME_QUESTION


def says_no_more_than(question: str, plain: str, title: str) -> bool:
    """Whether `question` asks only what `plain` does ("What does … mean to you?", the name left out),
    whatever `title` is called in it: some of a name, or "the word 'polycule'"."""
    name = terms(title)

    def rest(text: str) -> list[str]:
        return [w for w in re.findall(r"\w+", text.casefold()) if w not in name]

    return fuzz.ratio(rest(question), rest(plain)) >= SAME_REST


def _names(question: str) -> set[str]:
    return {w for w in re.findall(r"\w+", question)[1:] if w[:1].isupper()}


def _prompt(topic: Topic, said: Sequence[tuple[str, str]]) -> str:
    lines = ["Background, already known:"] if topic.related else []
    for linked in topic.related[:RELATED]:
        text = " ".join(excerpt(_background(linked, topic), topic.title, RELATED_CHARS).split())
        lines.append(f"- {linked.title}{f': {text}' if text else ''}")
    lines += [
        "The note to ask about:",
        f"title: {topic.title}",
        f"kind: {topic.kind}",
        f"note: {excerpt(topic.text, topic.title, NOTE_CHARS) or '(empty)'}",
    ]
    for question, answer in said:
        lines += [f"you asked: {question}", f"they said: {answer}"]
    return "\n".join([*lines, f"Ask about: {topic.title}"])


def _background(linked: Linked, topic: Topic) -> str:
    """What a linked note adds. Of a page about someone or something else, only the parts that mention this subject."""
    if linked.kind not in ENTITY_KINDS or topic.kind not in ENTITY_KINDS:
        return linked.text
    subject = terms(topic.title)
    return "\n".join(p for p in passages(linked.text, RELATED_CHARS) if subject & terms(p))


def _language_name(language: str) -> str:
    try:
        return Locale.parse(language).english_name or language
    except (UnknownLocaleError, ValueError):
        return language
