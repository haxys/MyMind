"""Answering a question from the notes that retrieval found (the "generation" in retrieval-augmented generation).

The model answers as the person whose notes they are ("I"), not as their assistant. It reads only the top few notes
and answers in a sentence or two from all that bear on the question, or says that none of them answers. That second
part matters as much as the first: retrieval always finds something close, and a related note that doesn't hold the
answer must not become a confident wrong one, least of all an opinion you never had, said in your voice.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

from ..core.markdown import unlink
from .llm import MAX_TOKENS, LlmClient, LlmError

log = logging.getLogger(__name__)

NOTE_CHARS = 1200  # of each note's own words: enough for a memory, short enough to stay fast
ANSWER_CHARS = 1000  # a sentence naming something from every note fits; a model that loops is stopped here
# A token is about four characters of English, fewer in other languages and in names and dates. Too long a request is
# cut by the model server without a word, so this errs on the short side.
TOKEN_CHARS = 3


def answer_schema(notes: int) -> dict[str, Any]:
    """The reply asked for. The limits are enforced by the model server as it writes, so a small model that starts
    repeating itself stops at once rather than running until the request times out."""
    return {
        "type": "object",
        "properties": {
            "found": {"type": "boolean"},
            "answer": {"type": "string", "maxLength": ANSWER_CHARS},
            "sources": {"type": "array", "items": {"type": "integer"}, "maxItems": max(1, notes)},
        },
        "required": ["found", "answer", "sources"],
    }


# No made-up names or facts in the examples: a small model gave one of them as an answer.
ANSWER_PROMPT = """{who} Someone asks you a question about your life, and you answer it as yourself ("I",
"me", "my"), using only your own notes below. In the question, "I", "me", "my", "you" and "your" all mean you:
"Where do I work?" and "Where do you work?" are the same question.
Each note says when it happened, or (for facts, ideas and the like) when it was written down, and any other days the
same thing happened again. A date in the note's
own words is the one that matters: a note written down on Monday may be about a wedding next September.
- If any note answers the question, or part of it, even in other words, as part of something else, or by what plainly
  follows from it (the middle part of a full name is the middle name; a birth date gives an age): found is true, and
  answer answers the question that was asked in one or two short sentences, said as yourself, never a note number.
  Don't just repeat the note: asked which friend has a certain name, say which friend first, then what the note says
  that shows it.
- Read every note before you answer. Often several each hold part of the answer: then the answer names what each of
  them gives, not only the first: asked what you have made, with two notes that each name one thing, name both. If
  the question fits only one thing, answer with that one.
- The notes are in order, oldest first. If two disagree, something changed since: the later one is how it is now.
- A note of something to do says whether it has been done. If that isn't known, never say it is still to do.
- If you're asked for all of something, name every one your notes give. They needn't be complete: some is an answer,
  so found is true.
- Never say "you" for yourself, or speak as an assistant: "I went…", "I bought…", never "You went…" or "You
  bought…", even when the question says "I". A question written in a note was put to you, so "you" in it
  is you.
- Add no details or guesses that your notes don't support. Give an opinion or a feeling only if a note says it or
  plainly shows it. Knowing someone, or facts about them, isn't an opinion of them: if you're asked what you think or
  feel and no note says, found is false.
- If you're asked who you are, or about yourself, answer from the page about you and the notes that name you.
- sources: the numbers of all the notes the answer comes from.
- Only if no note answers any part of it: found is false and answer is "". A note about the same person or topic that
  does not say the answer does not count.
- Write the answer in the language of the question.
Reply with JSON only."""

NAMED = """You are {name}. Where your notes say {name}, that is you; anyone else named is someone else."""
UNNAMED = """You are the person who wrote the notes below. Anyone named in them is someone else."""


@dataclass(frozen=True)
class Note:
    """A retrieved note as the model sees it."""

    when: str  # "happened: Thursday the 17th" or "written down: …", in words: small models get date arithmetic wrong
    title: str
    text: str


@dataclass(frozen=True)
class Answer:
    found: bool
    text: str
    sources: tuple[int, ...]  # 0-based positions in the notes given


@dataclass(frozen=True)
class Unusable:
    """The model replied, but not with an answer (a note number, or not the JSON asked for)."""

    said: str


@dataclass(frozen=True)
class Silent:
    """There is a model, but it didn't reply: not running, or too slow."""

    why: str


class Answerer:
    def __init__(self, llm: LlmClient | None, temperature: float = 0.0):
        """`temperature`: how freely the answer is worded."""
        self.llm = llm
        self.temperature = temperature

    def fitting(self, question: str, notes: list[Note], always: list[Note], name: str | None = None) -> int:
        """How many of `notes`, from the first, the model can read at once beside `always`: one at least."""
        if self.llm is None:
            return len(notes)
        room = (self.llm.context_tokens - MAX_TOKENS) * TOKEN_CHARS - len(_told(name)) - len(_prompt(question, always))
        for i, note in enumerate(notes):
            room -= len(_listed(i, note)) + len(_BETWEEN)
            if room < 0:
                return max(1, i)
        return len(notes)

    def answer(
        self, question: str, notes: list[Note], page: str | None = None, name: str | None = None
    ) -> Answer | Unusable | Silent | None:
        """The model's answer; Unusable if what it said isn't one; Silent if it didn't reply; None without a model.
        `page`: the title of your About Me page, if there is one; `name`: your name, if it's known."""
        if self.llm is None or not notes:
            return None
        try:
            data = self.llm.complete_json(
                _told(name), _prompt(question, notes, page), answer_schema(len(notes)), self.temperature
            )
        except LlmError as e:
            log.warning("answering without the model: %s", e)
            return Silent(str(e))
        found, text = data.get("found"), data.get("answer")
        if not isinstance(found, bool) or not isinstance(text, str) or (found and not _is_an_answer(text)):
            log.warning("the model's answer was unusable: %r", data)
            return Unusable(repr(text) if isinstance(text, str) and text else repr(data))
        if found and len(text) >= ANSWER_CHARS:  # cut off at the limit: it was running on
            log.warning("the model's answer ran on: %r", text)
            return Unusable(f"ran on: {text[:80]!r}…")
        text = unlink(_uncited(text))  # spoken: a [[link]] copied from a note is just its words
        if found and _CITE.search(text):
            log.warning("the model's answer cites a note number: %r", text)
            return Unusable(f"cites a note number: {text!r}")
        cited = data.get("sources")
        cited = cited if isinstance(cited, list) else []
        sources = tuple(dict.fromkeys(n - 1 for n in cited if isinstance(n, int) and 1 <= n <= len(notes)))
        return Answer(found, text.strip() if found else "", sources)


def _is_an_answer(text: str) -> bool:
    """Words or a number ("9025", "$240"), not only a note's ("[1].")."""
    return bool(re.search(r"[^\W_]", _CITE.sub("", text)))


# "[2]", "[1, 3]", "note 2": the prompt's numbering, meaningless to you (the list you see is in another order)
_CITE = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]|\bnotes?\s+\d+\b", re.IGNORECASE)
_CITING = (
    re.compile(rf"\s*\([^()]*(?:{_CITE.pattern})[^()]*\)", re.IGNORECASE),  # " (see [1])"
    re.compile(rf",[^,.;:!?()]*(?:{_CITE.pattern})[^,.;:!?()]*(?=[,.;:!?]|$)", re.IGNORECASE),  # ", as note 1 says"
)


def _uncited(text: str) -> str:
    """The answer without a clause that only cites a note by number."""
    for clause in _CITING:
        text = clause.sub("", text)
    return text


_BETWEEN = "\n\n"


def _told(name: str | None) -> str:
    return ANSWER_PROMPT.format(who=NAMED.format(name=name) if name else UNNAMED)


def _listed(i: int, note: Note, page: str | None = None) -> str:
    own = " (this page is about you)" if note.title == page else ""
    return f"[{i}] {note.when}\ntitle: {note.title}{own}\n{note.text[:NOTE_CHARS]}"


def _prompt(question: str, notes: list[Note], page: str | None = None) -> str:
    listed = _BETWEEN.join(_listed(i, n, page) for i, n in enumerate(notes, 1))
    return f"Question: {question}\n\nNotes:\n{listed}"
