"""Answering a question from the vault: search, then the model reads the cards found, or your own words are read out."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from datetime import date, datetime

from .core.index import Index, NoteRow, SearchFilters
from .counting import Counter, Tally
from .nlu.answer import Answer, Answerer, Silent, Unusable
from .nlu.asked import Asked, Asks, asked_for
from .nlu.followup import in_full
from .nlu.llm import LlmClient, LlmError
from .nlu.names import names_in
from .nlu.when import find_when
from .phrasing import as_note, mid_sentence, sentence_end, spoken_answer
from .recall import Hit, Searcher, asks_opinion, is_copy
from .saying import ENGLISH, Replies, replies_for
from .tasks import Tasks, tasks_said

LATEST = 5  # cards about you that are read when the search finds nothing
# how an answer was made
HOW_NOTHING = "no card matched"
HOW_MODEL = "the model, from the cards found"
HOW_COUNTED = "counted: the notes that the model, asked about one at a time, said yes to"
HOW_UNCOUNTED = "not counted: the model stopped answering"
HOW_REFUSED = "the model: the cards found don't answer it"
HOW_UNSURE = "the closest card, flagged as unsure (the model found no answer)"
HOW_TASKS = "what your notes say is still to do"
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
    asked: str = ""  # for a question: what it was taken to ask, written out in full if it followed on from another
    more: tuple[str, ...] = ()  # the vault paths of things still to do that weren't read out yet
    unknown: int = 0  # how many things to do don't say whether they were done
    used: tuple[str, ...] = ()  # and the vault paths of the cards its answer comes from


@dataclass(frozen=True)
class Earlier:
    """The question asked just before, which the next one may lean on ("And who was with me?")."""

    question: str  # in full
    answer: str
    cards: tuple[str, ...]  # the vault paths of those it came from


Meanwhile = Callable[[str], None]


def quietly(_said: str) -> None:
    """For when nobody is listening: says nothing before the answer."""


def your_name(index: Index) -> str | None:
    """The title of your About Me page, once it's your name."""
    me = index.me()
    return me[0].title if me and me[0].title != replies_for(ENGLISH)("about_me_title") else None


class Answers:
    """Answers are said as you: MyMind is your memory, so its "I" is you."""

    def __init__(self, searcher: Searcher, llm: LlmClient | None, temperature: float = 0.0):
        """`temperature`: how freely the model words an answer."""
        self.searcher = searcher
        self.tasks = Tasks(searcher.memory.index)
        self.temperature = temperature
        self.counter = Counter(searcher)
        self.use_llm(llm)

    def use_llm(self, llm: LlmClient | None) -> None:
        self.llm = llm
        self.answerer = Answerer(llm, self.temperature)

    def answer(  # noqa: PLR0913, PLR0917 - what is asked, and how to say the answer
        self,
        question: str,
        spoken_at: datetime,
        when: str | None = None,
        say: Replies | None = None,
        language: str = ENGLISH,
        earlier: Earlier | None = None,
        meanwhile: Meanwhile = quietly,
        tasks_at_once: int | None = None,
    ) -> Reply:
        """Answer a question from the vault. `when`: its time phrase, if known (found in the question otherwise).
        `say`: the replies to answer with; `language`: the question's. `earlier`: the one it may follow on from.
        `meanwhile`: says something at once, when the answer will take a while. `tasks_at_once`: how many things to
        do are read out, if that's what it asks for (None: all)."""
        before: tuple[str, ...] = ()
        if earlier and self.llm and (full := in_full(self.llm, question, earlier.question, earlier.answer)):
            question, when, before = full, None, earlier.cards
        say = say or replies_for(ENGLISH)
        reply = None
        if self.llm and (asked := asked_for(self.llm, question, language)):  # each kind has its own way of answering
            if asked.asks is Asks.OPEN_TASKS:
                reply = self._still_to_do(question, spoken_at.date(), say, tasks_at_once)
            else:
                reply = self._counted(self.llm, question, asked, spoken_at, say, language, meanwhile)
        reply = reply or self._answer(question, spoken_at, when, say, language, before)
        return replace(reply, asked=question)

    def _still_to_do(self, question: str, today: date, say: Replies, at_once: int | None) -> Reply | None:
        """What is still to do, the soonest due first. None if nothing is for someone the question names: a note may
        still say what became of it."""
        people, _ = names_in(question, self.searcher.memory.index.entities())
        found = self.tasks.still_open(people)
        if not found and people:
            return None
        if not found:
            said, read = say("no_open_tasks"), found
        else:
            read = found[:at_once]
            said = f"{say.count('open_tasks', len(found))} {tasks_said(read, today, say)}"
        unknown = 0 if people else len(self.tasks.unknown())
        if unknown and at_once is None:  # nobody to offer to go through them with
            said = f"{said} {say.count('tasks_unknown', unknown)}"
        return Reply(
            said,
            read[0].path if read else None,
            tuple(Found(n.title, n.path, n.day, None, ()) for n in found),
            HOW_TASKS,
            more=tuple(n.path for n in found[len(read) :]),
            unknown=unknown,
            used=tuple(n.path for n in read),
        )

    def _counted(  # noqa: PLR0913, PLR0917 - what is asked, and how to say the answer
        self,
        llm: LlmClient,
        question: str,
        asked: Asked,
        spoken_at: datetime,
        say: Replies,
        language: str,
        meanwhile: Meanwhile,
    ) -> Reply | None:
        """How many times, or when last, going through the notes one by one; None if no note tells of it."""
        name = your_name(self.searcher.memory.index)
        try:
            tally = self.counter.count(
                llm, question, asked, spoken_at, language, name, lambda: meanwhile(say("let_me_count"))
            )
        except LlmError as e:
            return Reply(say("couldnt_count"), how=f"{HOW_UNCOUNTED} ({e})")
        return _total(tally, spoken_at.date(), say) if tally else None

    def _answer(  # noqa: PLR0913, PLR0917 - what is asked, and how to say the answer
        self,
        question: str,
        spoken_at: datetime,
        when: str | None,
        say: Replies,
        language: str,
        before: tuple[str, ...],
    ) -> Reply:
        """`before`: cards to read whatever the search finds."""
        phrase = when or find_when(question, language)
        hits = self._with(before, self.searcher.ask(question, phrase, spoken_at, language=language))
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
        repeated = {note.id for note, again in chosen if again}
        answer = self.answerer.answer(question, [notes[i] for i in order] + about_you, me.title if me else None, name)
        reply = self._reply(answer, hits, read, today, say, question)
        if isinstance(answer, Answer) and answer.found:
            cited = [read[i] for i in answer.sources]
            reply = replace(reply, used=tuple(n.path for n in cited) or ((reply.card,) if reply.card else ()))
            day = None if any(n.id in repeated for n in cited) else _day_of(cited, today)
            if day and not say.names_day(reply.text, day, today):
                spoken = mid_sentence(say.date(day, today), day, today)
                reply = replace(reply, text=say("from_day", said=reply.text, date=spoken))
        # it answers for the notes it read, not all
        if len(hits) < total and reply.how in (HOW_MODEL, HOW_REFUSED, HOW_UNSURE):
            return replace(reply, text=say("not_all_read", said=reply.text, read=len(hits), found=total))
        return reply

    def _with(self, before: tuple[str, ...], hits: list[Hit]) -> list[Hit]:
        """What the search found, and before it any cards in `before` that it missed."""
        index, found = self.searcher.memory.index, {h.note.path for h in hits}
        missed = (index.at(path) for path in before if path not in found)
        return [*(Hit(n, 0.0, None, None, None) for n in missed if n is not None), *hits]

    def _reply(  # noqa: PLR0913, PLR0917 - what was found, what was made of it, and how to say it
        self,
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
        if isinstance(answer, Answer):
            close = self._closest(hits, question)
            if close is None:
                return Reply(say("not_in_notes"), None, found, HOW_REFUSED)
            own_words = spoken_answer(close, today, say, question)
            return Reply(say("unsure", said=own_words), close.path, found, HOW_UNSURE)
        own_words = spoken_answer(hits[0].note, today, say, question)
        return _in_your_words(answer, hits[0].note.path, own_words, say, found)

    def _closest(self, hits: list[Hit], question: str) -> NoteRow | None:
        """The card to offer, flagged as unsure, when the model found no answer: one that both searches put first and
        that is close in meaning. Either by itself finds something for any question. None for
        what you think or feel: a card that doesn't say must not seem to."""
        if asks_opinion(self.searcher.memory.index, question):
            return None
        enough = self.searcher.min_similarity
        both = (h for h in hits if h.keyword_rank == 1 and h.meaning_rank == 1)
        return next((h.note for h in both if h.similarity is not None and h.similarity >= enough), None)

    def _about(self, me: NoteRow, have: set[str]) -> list[NoteRow]:
        """Your own page; when the search found nothing, the latest cards about you too, up to LATEST in all."""
        notes = [me]
        if not have:
            cards = self.searcher.memory.index.find("", SearchFilters(people=(me.title,)), LATEST)
            notes += [c.note for c in cards if c.note.id != me.id][: LATEST - 1]
        return [n for n in notes if n.id not in have]


def _total(tally: Tally, today: date, say: Replies) -> Reply:
    notes = [h.note for h in tally.hits]
    last = date.fromisoformat(notes[0].day or "")
    spoken = mid_sentence(say.date(last, today), last, today)
    if tally.asks == Asks.WHEN_LAST:
        said, notes = say("last_time", date=spoken), notes[:1]
    else:
        said = say.count("counted_at_least" if tally.more else "counted", len(notes), date=spoken)
    found = tuple(Found.of(h) for h in tally.hits)
    return Reply(said, notes[0].path, found, f"{HOW_COUNTED} ({tally.event})", used=tuple(n.path for n in notes))


def _in_your_words(
    answer: Unusable | Silent | None, path: str, own_words: str, say: Replies, found: tuple[Found, ...]
) -> Reply:
    """What to say when the model couldn't be asked, or said nothing usable: `own_words`, the best card's as you said
    it."""
    if answer is None:
        return Reply(own_words, path, found, HOW_NO_MODEL)
    if isinstance(answer, Unusable):
        return Reply(own_words, path, found, f"{HOW_UNUSABLE} ({answer.said})")
    # not passed off as the answer: other notes may say more
    return Reply(say("model_silent", said=own_words), path, found, f"{HOW_SILENT} ({answer.why})")


def _day_of(notes: list[NoteRow], today: date) -> date | None:
    """The one day that `notes` are all from: when it happened, or for what was still to come, when it was written
    down. None if they are from several, or any is a page (written over time)."""
    days = set()
    for note in notes:
        ahead = note.type == "task" or (note.day or "") > today.isoformat()
        days.add(None if note.is_page else (note.created or "")[:10] if ahead else note.day)
    day = days.pop() if len(days) == 1 else None
    return date.fromisoformat(day) if day else None


def _different(notes: Iterable[NoteRow]) -> list[tuple[NoteRow, list[NoteRow]]]:
    """The notes the model reads: those that differ, each with its copies (the same thing written down again on other
    days), so a small model isn't given the same note five times, and every time still counts."""
    chosen: list[tuple[NoteRow, list[NoteRow]]] = []
    for note in notes:
        copied = next((again for first, again in chosen if is_copy(first, note)), None)
        if copied is not None:
            copied.append(note)
        else:
            chosen.append((note, []))
    return chosen
