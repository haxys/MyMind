"""Answering a question from the notes that retrieval found (the "generation" in retrieval-augmented generation).

The model reads only the top few notes and answers in a sentence or two, or says that none of them answers. That
second part matters as much as the first: retrieval always finds something close, and a related note that doesn't
hold the answer must not become a confident wrong one.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

from ..core.markdown import unlink
from .llm import LlmClient, LlmError

log = logging.getLogger(__name__)

NOTE_CHARS = 1200  # of each note's own words: enough for a memory, short enough to stay fast
ANSWER_CHARS = 300  # one or two short sentences fit with room to spare; a model that loops is stopped here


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


ANSWER_PROMPT = """You answer a person's question about their own life, using only their notes below.
Each note says when it happened, or (for facts, ideas and the like) when it was written down, and any other days the
same thing happened again. A date in the note's
own words is the one that matters: a note written down on Monday may be about a wedding next September.
- If a note answers the question, even in other words, as part of something else, or by what plainly follows from
  it (the middle part of a full name is the middle name; a birth date gives an age): found is true, and answer
  answers the question that was asked, in your own words, in one or two short sentences spoken to them ("you",
  "your"), never a note number. Don't just repeat the note: "which friend has June in her name?" is answered
  "Nora: her full name is Nora June Hale.", not "Nora June Hale is your friend." Add no details, guesses or
  opinions that the notes don't support.
- If they ask who they are, or about themselves, answer from the page about them and the notes that name them.
- sources: the numbers of the notes the answer comes from.
- Only if no note answers it: found is false and answer is "". A note about the same person or topic that does not
  say the answer does not count.
- Write the answer in the language of the question.
Reply with JSON only."""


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


class Answerer:
    def __init__(self, llm: LlmClient | None, temperature: float = 0.0):
        """`temperature`: how freely the answer is worded."""
        self.llm = llm
        self.temperature = temperature

    def answer(self, question: str, notes: list[Note], you: str | None = None) -> Answer | Unusable | None:
        """The model's answer; Unusable if what it said isn't one; None if there is no model or it didn't reply.
        `you`: the name of the person asking, if known."""
        if self.llm is None or not notes:
            return None
        try:
            data = self.llm.complete_json(
                ANSWER_PROMPT, _prompt(question, notes, you), answer_schema(len(notes)), self.temperature
            )
        except LlmError as e:
            log.warning("answering without the model: %s", e)
            return None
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
    """Words, not a bare note number ("[1].")."""
    return bool(re.search(r"[^\W\d_]", text))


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


def _prompt(question: str, notes: list[Note], you: str | None = None) -> str:
    own = " (this page is about the person asking)"
    listed = "\n\n".join(
        f"[{i}] {n.when}\ntitle: {n.title}{own if n.title == you else ''}\n{n.text[:NOTE_CHARS]}"
        for i, n in enumerate(notes, 1)
    )
    who = (
        f'The person asking is {you}: where the notes say {you}, they mean the person asking ("you" in your answer).'
        " Anyone else the notes name is someone else.\n\n"
    )
    return f"{who if you else ''}Question: {question}\n\nNotes:\n{listed}"
