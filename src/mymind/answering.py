"""Answering a question from the vault: search, then the model reads the best cards, or your own words are read out."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

from rapidfuzz import fuzz

from .core.index import NoteRow
from .core.naming import norm_key
from .nlu.answer import Answerer, Unusable
from .nlu.llm import LlmClient
from .nlu.when import find_when
from .phrasing import as_note, sentence_end, spoken_answer
from .recall import Hit, Searcher
from .saying import ENGLISH, Replies, replies_for

ANSWER_FROM = 3  # cards the model reads to answer
MATCHES = 5  # cards listed with an answer
COPY_SCORE = 90  # out of 100: summaries this alike, under the same title, are the same thing written down again
# how an answer was made
HOW_NOTHING = "no card matched"
HOW_MODEL = "the model, from the cards found"
HOW_REFUSED = "the model: the cards found don't answer it"
HOW_UNSURE = "the closest card, flagged as unsure (the model found no answer, but both searches agree)"
HOW_NO_MODEL = "your own words: no model, or it didn't reply"
HOW_UNUSABLE = "your own words: the model's answer wasn't an answer"


@dataclass(frozen=True)
class Found:
    """A card that matched a question, for showing (the spoken answer is the first)."""

    title: str
    path: str
    date: str | None
    similarity: float | None  # cosine similarity to the question; None without the embedding model
    found_by: tuple[str, ...]  # "keywords", "meaning"

    @classmethod
    def of(cls, hit: Hit) -> Found:
        by = (("keywords",) if hit.keyword_rank else ()) + (("meaning",) if hit.meaning_rank else ())
        note = hit.note
        return cls(note.title, note.path, note.day, hit.similarity, by)


@dataclass(frozen=True)
class Reply:
    text: str
    card: str | None = None  # vault path of the card this reply is about
    matches: tuple[Found, ...] = ()  # for a question: the cards found, best first
    how: str = ""  # for a question: how the answer was made (shown by `mymind ask` and the answer eval)
    asks: bool = False  # it ends with a question (yes-or-no, or an interview's): the next thing said answers it
    waits_s: float | None = None  # how long the question stays open (an interview's); None: until you next speak


class Answers:
    def __init__(self, searcher: Searcher, llm: LlmClient | None, temperature: float = 0.0):
        """`temperature`: how freely the model words an answer."""
        self.searcher = searcher
        self.temperature = temperature
        self.answerer = Answerer(llm, temperature)

    def use_llm(self, llm: LlmClient | None) -> None:
        self.answerer = Answerer(llm, self.temperature)

    def answer(
        self,
        question: str,
        spoken_at: datetime,
        when: str | None = None,
        say: Replies | None = None,
        language: str = ENGLISH,
    ) -> Reply:
        """Answer a question from the vault. `when`: its time phrase, if known (found in the question otherwise).
        `say`: the replies to answer with; `language`: the question's."""
        say = say or replies_for(ENGLISH)
        phrase = when or find_when(question, language)
        hits = self.searcher.ask(question, phrase, spoken_at, limit=MATCHES, language=language)
        if not hits:
            return Reply(say("nothing_found"), how=HOW_NOTHING)
        found = tuple(Found.of(h) for h in hits)
        today = spoken_at.date()
        chosen = _different(h.note for h in hits)
        read = [note for note, _ in chosen]
        me = self.searcher.memory.index.me()
        you = me[0].title if me else None
        answer = self.answerer.answer(question, [as_note(note, today, again, question) for note, again in chosen], you)
        if answer is None or isinstance(answer, Unusable):  # the best card, in your own words
            note = hits[0].note
            how = HOW_NO_MODEL if answer is None else f"{HOW_UNUSABLE} ({answer.said})"
            return Reply(spoken_answer(note, today, say, question), note.path, found, how)
        if not answer.found:
            top = hits[0]
            if top.keyword_rank == 1 and top.meaning_rank == 1:  # both searches agree: offer it, flagged as unsure
                said = say("unsure", said=spoken_answer(top.note, today, say, question))
                return Reply(said, top.note.path, found, HOW_UNSURE)
            return Reply(say("not_in_notes"), None, found, HOW_REFUSED)
        note = read[answer.sources[0]] if answer.sources else read[0]
        return Reply(sentence_end(answer.text), note.path, found, HOW_MODEL)


def _different(notes: Iterable[NoteRow]) -> list[tuple[NoteRow, list[NoteRow]]]:
    """The notes the model reads: the best ANSWER_FROM that differ, each with its copies (the same thing written down
    again on other days), so three copies of one note don't crowd out a different one, and still count."""
    chosen: list[tuple[NoteRow, list[NoteRow]]] = []
    for note in notes:
        copied = next((again for first, again in chosen if _is_copy(first, note)), None)
        if copied is not None:
            copied.append(note)
        elif len(chosen) < ANSWER_FROM:
            chosen.append((note, []))
    return chosen


def _is_copy(a: NoteRow, b: NoteRow) -> bool:
    return norm_key(a.title) == norm_key(b.title) and fuzz.ratio(norm_key(a.summary), norm_key(b.summary)) >= COPY_SCORE
