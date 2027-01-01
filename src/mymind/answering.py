"""Answering a question from the vault: search, then the model reads the cards found, or your own words are read out."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import date, datetime

from rapidfuzz import fuzz

from .core.index import Index, NoteRow, SearchFilters
from .core.naming import norm_key
from .nlu.answer import Answer, Answerer, Silent, Unusable
from .nlu.llm import LlmClient
from .nlu.when import find_when
from .phrasing import as_note, sentence_end, spoken_answer
from .recall import Hit, Searcher
from .saying import ENGLISH, Replies, replies_for

LATEST = 5  # cards about you that are read when the search finds nothing
COPY_SCORE = 90  # out of 100: summaries this alike, under the same title, are the same thing written down again
# how an answer was made
HOW_NOTHING = "no card matched"
HOW_MODEL = "the model, from the cards found"
HOW_REFUSED = "the model: the cards found don't answer it"
HOW_UNSURE = "the closest card, flagged as unsure (the model found no answer, but both searches agree)"
HOW_NO_MODEL = "your own words: no model"
HOW_SILENT = "your own words: the model didn't reply"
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


def your_name(index: Index) -> str | None:
    """The title of your About Me page, once it's your name."""
    me = index.me()
    return me[0].title if me and me[0].title != replies_for(ENGLISH)("about_me_title") else None


class Answers:
    """Answers are said as you: MyMind is your memory, so its "I" is you."""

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
        hits = self.searcher.ask(question, phrase, spoken_at, language=language)
        chosen = _different(h.note for h in hits)
        me = next(iter(self.searcher.memory.index.me()), None)
        # only you can ask, so the model always has your page, whatever the search found
        yours = self._about(me, {h.note.id for h in hits}) if me else []
        if not (chosen or yours):
            return Reply(say("nothing_found"), how=HOW_NOTHING)
        today, name = spoken_at.date(), your_name(self.searcher.memory.index)
        notes = [as_note(note, today, again, question) for note, again in chosen]  # best first, to see which fit
        about_you = [as_note(note, today, question=question) for note in yours]
        fit = self.answerer.fitting(question, notes, about_you, name) if notes else 0
        ids = {n.id for note, again in chosen[:fit] for n in (note, *again)}
        total, hits = len(hits), [h for h in hits if h.note.id in ids]
        # read oldest first, so that the newest of two that disagree can be told from the other
        order = sorted(range(fit), key=lambda i: max(n.day or "" for n in (chosen[i][0], *chosen[i][1])))
        read = [*(chosen[i][0] for i in order), *yours]
        answer = self.answerer.answer(question, [notes[i] for i in order] + about_you, me.title if me else None, name)
        reply = self._reply(answer, hits, read, today, say, question)
        if len(hits) < total and reply.how in (HOW_MODEL, HOW_REFUSED):  # it answers for the notes it read, not all
            return replace(reply, text=say("not_all_read", said=reply.text, read=len(hits), found=total))
        return reply

    @staticmethod
    def _reply(  # noqa: PLR0913, PLR0917 - what was found, what was made of it, and how to say it
        answer: Answer | Unusable | Silent | None,
        hits: list[Hit],
        read: list[NoteRow],
        today: date,
        say: Replies,
        question: str,
    ) -> Reply:
        found = tuple(Found.of(h) for h in hits)
        if isinstance(answer, Answer) and answer.found:
            best = hits[0].note if hits else read[0]
            note = read[answer.sources[0]] if answer.sources else best
            if not hits:
                found = (Found(note.title, note.path, note.day, None, ()),)
            return Reply(sentence_end(answer.text), note.path, found, HOW_MODEL)
        if not hits:
            return Reply(say("nothing_found"), how=HOW_NOTHING)
        own_words = spoken_answer(hits[0].note, today, say, question)
        return _without_an_answer(answer, hits[0], own_words, say, found)

    def _about(self, me: NoteRow, have: set[str]) -> list[NoteRow]:
        """Your own page; when the search found nothing, the latest cards about you too, up to LATEST in all."""
        notes = [me]
        if not have:
            cards = self.searcher.memory.index.find("", SearchFilters(people=(me.title,)), LATEST)
            notes += [c.note for c in cards if c.note.id != me.id][: LATEST - 1]
        return [n for n in notes if n.id not in have]


def _without_an_answer(
    answer: Answer | Unusable | Silent | None, top: Hit, own_words: str, say: Replies, found: tuple[Found, ...]
) -> Reply:
    """What to say when the model gave no answer. `own_words`: the best card's, as you said it."""
    path = top.note.path
    if answer is None:
        return Reply(own_words, path, found, HOW_NO_MODEL)
    if isinstance(answer, Unusable):
        return Reply(own_words, path, found, f"{HOW_UNUSABLE} ({answer.said})")
    if isinstance(answer, Silent):  # not passed off as the answer: other notes may say more
        return Reply(say("model_silent", said=own_words), path, found, f"{HOW_SILENT} ({answer.why})")
    if top.keyword_rank == 1 and top.meaning_rank == 1:  # both searches agree: offer it, flagged as unsure
        return Reply(say("unsure", said=own_words), path, found, HOW_UNSURE)
    return Reply(say("not_in_notes"), None, found, HOW_REFUSED)


def _different(notes: Iterable[NoteRow]) -> list[tuple[NoteRow, list[NoteRow]]]:
    """The notes the model reads: those that differ, each with its copies (the same thing written down again on other
    days), so a small model isn't given the same note five times, and every time still counts."""
    chosen: list[tuple[NoteRow, list[NoteRow]]] = []
    for note in notes:
        copied = next((again for first, again in chosen if _is_copy(first, note)), None)
        if copied is not None:
            copied.append(note)
        else:
            chosen.append((note, []))
    return chosen


def _is_copy(a: NoteRow, b: NoteRow) -> bool:
    return norm_key(a.title) == norm_key(b.title) and fuzz.ratio(norm_key(a.summary), norm_key(b.summary)) >= COPY_SCORE
