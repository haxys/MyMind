"""What "ask me something" asks about (design §14, item 9).

With a model, `ModelQuestions`: the notes with the least written and the fewest links, the ones mentioned most first,
each asked about with a question the model writes from the note, and follow-ups built on what you answer.

Without one, `VaultQuestions`, the gaps in what you've remembered. Three kinds of gap, taking turns: someone you
mention often but not how you met, a place with no story, and an event with no date. Each subject has a first
question and two follow-ups. A question once answered is never asked again, and a skipped subject rests for a while;
both are kept in a small file beside the index, so they last across interviews and restarts. A question asked but
left unanswered (you stopped, or went quiet) can come back.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import chain, zip_longest
from pathlib import Path

from .core.card import EntityKind
from .core.files import write_whole
from .core.index import Connected, Index, NoteRow
from .core.markdown import unlink
from .interview import Ask
from .nlu.llm import LlmClient
from .nlu.question import Linked, QuestionWriter, Topic, says_no_more_than
from .saying import ENGLISH, Replies, replies_for

log = logging.getLogger(__name__)

REST = timedelta(days=30)  # how long a skipped subject (or, with a model, one asked about) isn't asked about
WORDS_STEP = 25  # with a model: a note this many words longer counts as half as sparse
PLAIN_QUESTION = "tell_me"  # "Tell me something about {name}.": when the model writes nothing better
VAGUE_QUESTION = "vague_question"  # "What does {name} mean to you?": hardly makes sense of most things
OFTEN = 2  # cards naming someone before "how did you meet?" is worth asking
STORY = 2  # cards about a place before it has a story
MET = re.compile(
    r"\b(?:met|meet|meeting|introduced|childhood|coworker|colleague|(?:friend|mentor|neighbou?r|partner)s? from)\b",
    re.IGNORECASE,
)
_KIN = (
    r"(?:mom|mum|mother|dad|father|grand\w*|nana|granny|aunt\w*|uncle|cousin|brother|sister|son|daughter|wife|"
    r"husband|stepmom|stepdad)"
)
KIN_NAME = re.compile(rf"\b{_KIN}\b", re.IGNORECASE)  # "Mom", "Grandma Rose", "Uncle John"
KIN_NOTES = re.compile(rf"^\W*(?:my\s+)?{_KIN}\b", re.IGNORECASE)  # a page that starts "Cousin, …"


@dataclass(frozen=True)
class Gap:
    """A subject worth asking about: what it is, and its questions in order, each with what its answer is about."""

    subject: str
    about: str
    kind: str
    keys: tuple[str, ...]  # its questions' reply entries, in order (each with a "…_topic" entry)
    note: str = ""  # the id of the note it's about, if known

    def ask(self, key: str) -> Ask:
        english = replies_for(ENGLISH)
        text, topic = english(key, name=self.about), english(f"{key}_topic", name=self.about)
        return Ask(self.subject, text, self.about, self.kind, topic, key, self.note)


def person_gap(name: str) -> Gap:
    return Gap(f"person:{name}", name, "person", ("person_meet", "person_together", "person_moment"))


def family_gap(name: str) -> Gap:
    """Family: you didn't meet them, so the question is about a memory."""
    return Gap(f"person:{name}", name, "person", ("family_memory", "family_taught", "family_remember"))


def place_gap(name: str) -> Gap:
    return Gap(f"place:{name}", name, "place", ("place_story", "place_last", "place_with"))


def undated_gap(note: NoteRow) -> Gap:
    return Gap(f"card:{note.id}", note.title, "card", ("card_when", "card_who", "card_memorable"), note.id)


def _asked_id(subject: str, key: str) -> str:
    return f"{subject}#{key}"


class Asked:
    """The questions answered and the subjects resting, kept in a JSON file."""

    def __init__(self, path: Path):
        self.path = path
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.answered: set[str] = set(data.get("answered", []))
        self.resting: dict[str, str] = dict(data.get("resting", {}))  # subject -> until (ISO time)

    def save(self) -> None:
        data = {"answered": sorted(self.answered), "resting": self.resting}
        write_whole(self.path, json.dumps(data, indent=1, ensure_ascii=False))

    def rests(self, subject: str, now: datetime) -> bool:
        until = self.resting.get(subject)
        return until is not None and now < datetime.fromisoformat(until)


class VaultQuestions:
    """A `QuestionSource` that finds gaps in the vault's index."""

    def __init__(self, index: Index, path: Path, now: Callable[[], datetime] = lambda: datetime.now().astimezone()):
        self.index = index
        self.asked = Asked(path)
        self.now = now
        self._gaps: dict[str, Gap] = {}  # subjects asked about, for their follow-ups

    def new_subject(self, avoid: Collection[str] = (), language: str = ENGLISH) -> Ask | None:
        now = self.now()
        for gap in self._gaps_by_turns():
            if gap.subject in avoid or self.asked.rests(gap.subject, now):
                continue
            if ask := self._next(gap):
                self._gaps[gap.subject] = gap
                return ask
        return None

    def follow_up(self, asked: Ask, answer: str, language: str = ENGLISH) -> Ask | None:
        gap = self._gaps.get(asked.subject)
        return self._next(gap, after=asked.key) if gap else None

    def answered(self, asked: Ask) -> None:
        self.asked.answered.add(_asked_id(asked.subject, asked.key))
        self.asked.save()

    def unanswered(self, asked: Ask) -> None:
        self.asked.answered -= {_asked_id(asked.subject, asked.key), asked.text}
        self.asked.save()

    def rest(self, subject: str) -> None:
        self.asked.resting[subject] = (self.now() + REST).isoformat()
        self.asked.save()

    def _next(self, gap: Gap, after: str | None = None) -> Ask | None:
        """The gap's first question not yet answered (after the one just asked, for a follow-up)."""
        keys = list(gap.keys)
        later = keys[keys.index(after) + 1 :] if after in keys else keys
        key = next((k for k in later if not self._was_answered(gap, k)), None)
        return gap.ask(key) if key else None

    def _was_answered(self, gap: Gap, key: str) -> bool:
        """Answered in any language (or, before questions had keys, kept by their English text)."""
        answered = self.asked.answered
        return _asked_id(gap.subject, key) in answered or gap.ask(key).text in answered

    def _gaps_by_turns(self) -> Iterator[Gap]:
        """Every gap, one of each kind in turn: a person, a place, an event, a person…"""
        kinds = (self._people(), self._places(), self._undated())
        quiet = self.index.kept_quiet()
        gaps = (gap for gap in chain.from_iterable(zip_longest(*kinds)) if gap is not None)
        return (gap for gap in gaps if not self._notes_of(gap) & quiet)

    def _notes_of(self, gap: Gap) -> set[str]:
        """The note a gap is in: the card itself, or the pages with that name."""
        return {gap.note} if gap.note else {n.id for n in self.index.resolve(gap.about) if n.type == gap.kind}

    def _people(self) -> list[Gap]:
        """People named on several cards: family, or others whose notes don't say how you met; most mentioned first."""
        mentions = self.index.mentions(EntityKind.PERSON.value)
        often = sorted(
            ((name, ids) for name, ids in mentions.items() if len(ids) >= OFTEN), key=lambda m: (-len(m[1]), m[0])
        )
        gaps = []
        for name, ids in often:
            pages = self.index.resolve(name)
            if KIN_NAME.search(name) or any(KIN_NOTES.match(p.summary) for p in pages):
                gaps.append(family_gap(name))
            elif not self._says_how_met([*(self.index.get(i) for i in ids), *pages]):
                gaps.append(person_gap(name))
        return gaps

    @staticmethod
    def _says_how_met(notes: Iterable[NoteRow | None]) -> bool:
        return any(n is not None and MET.search(n.text) for n in notes)

    def _places(self) -> list[Gap]:
        """Places with hardly a card about them, and no sections of their own; the least told first."""
        mentions = self.index.mentions(EntityKind.PLACE.value)
        untold = sorted(((name, len(ids)) for name, ids in mentions.items() if len(ids) < STORY), key=lambda m: m[::-1])
        return [place_gap(name) for name, _ in untold if not any(p.sections for p in self.index.resolve(name))]

    def _undated(self) -> list[Gap]:
        return [undated_gap(note) for note in self.index.undated("event")]


ANSWER_HEADING = "## Question"  # on an answer saved as a card of its own, as they were before 0.6
_ASKED = re.compile(rf"^(?:### (?P<on_card>.+)|{ANSWER_HEADING}\s*\n\s*(?P<own_card>.+))$", re.MULTILINE)


def is_answer(note: NoteRow) -> bool:
    """An interview answer saved as a card of its own."""
    return note.sections.startswith(ANSWER_HEADING)


def questions_in(sections: str) -> list[str]:
    """The interview questions already answered in a note's sections."""
    return [
        q for m in _ASKED.finditer(sections) if (q := (m["on_card"] or m["own_card"]).strip()).endswith(("?", "？"))
    ]


def sparseness(c: Connected) -> float:
    """How much a note is worth asking about: mentioned often, with little written and few links, scores high."""
    words = len(c.note.text.split())
    return (1 + c.mentioned_in) / ((1 + words / WORDS_STEP) * (1 + c.links_out))


def ranked(index: Index) -> list[Connected]:
    """Every note, the most worth asking about first; never an answer, which would only be asked about again, nor one
    you don't want brought up."""
    quiet = index.kept_quiet()
    notes = (c for c in index.connected() if not is_answer(c.note) and c.note.id not in quiet)
    return sorted(notes, key=lambda c: (-sparseness(c), c.note.title))


def topic_of(index: Index, c: Connected) -> Topic:
    """A note as the model is shown it, to ask about, with what the notes linked to it (either way) say: answers
    about it first, then what it links to, then the newest of those that link to it."""
    note, own, quiet = c.note, len(c.related) - c.mentioned_in, index.kept_quiet()
    linked = [*c.related[:own], *sorted(c.related[own:], key=lambda r: (r.note and r.note.day) or "", reverse=True)]
    linked = [r for r in linked if r.note is None or r.note.id not in quiet]  # or a question could bring them up
    linked.sort(key=lambda r: not (r.note and is_answer(r.note)))
    texts = [note.sections, *(r.note.sections for r in linked if r.note)]
    return Topic(
        note.title,
        note.type,
        unlink(note.text),
        tuple(Linked(r.title, unlink(r.note.text), r.note.type) if r.note else Linked(r.title) for r in linked),
        tuple(unlink(q) for text in texts for q in questions_in(text)),
        you=any(me.id == note.id for me in index.me()),
    )


@dataclass(frozen=True)
class Written:
    """A question the model wrote (None: it wrote none that could be asked), for `mymind bench-questions`."""

    title: str
    question: str | None
    seconds: float


def bench(index: Index, llm: LlmClient, n: int, temperature: float, language: str = ENGLISH) -> list[Written]:
    """The opening questions the model writes for the `n` notes most worth asking about, timed."""
    writer = QuestionWriter(llm, temperature)
    written = []
    for c in ranked(index)[:n]:
        t0 = time.perf_counter()
        topic = topic_of(index, c)
        question = _specific(writer.write(topic, language=language), topic, replies_for(language))
        written.append(Written(c.note.title, question, time.perf_counter() - t0))
    return written


def _specific(question: str | None, topic: Topic, say: Replies) -> str | None:
    """`question`, unless it's too vague to be worth asking."""
    if question is None or not says_no_more_than(question, say(VAGUE_QUESTION, name=""), topic.title):
        return question
    log.info("the model's interview question was too vague: %r", question)
    return None


def _kind(note_type: str) -> str:
    """What an answer is filed on: a person's or a place's page, else a card."""
    return note_type if note_type in (EntityKind.PERSON.value, EntityKind.PLACE.value) else "card"


class ModelQuestions:
    """A `QuestionSource` whose questions the model writes, about the sparsest notes; `gaps` asks while there's no
    model (and keeps what was asked and what rests). `llm`: the model now (it can be switched while running)."""

    PREFIX = "note:"

    def __init__(  # noqa: PLR0913 - what it asks about, and what writes the questions
        self,
        index: Index,
        gaps: VaultQuestions,
        llm: Callable[[], LlmClient | None],
        *,
        temperature: float = 0.0,
        now: Callable[[], datetime] = lambda: datetime.now().astimezone(),
        replies: Callable[[str], Replies] = replies_for,
    ):
        """`replies`: what is said in a language ("en")."""
        self.replies = replies
        self.index = index
        self.gaps = gaps
        self.llm = llm
        self.temperature = temperature
        self.now = now
        self._topics: dict[str, Topic] = {}
        self._said: dict[str, list[tuple[str, str]]] = {}  # each subject's questions and answers, this interview

    def new_subject(self, avoid: Collection[str] = (), language: str = ENGLISH) -> Ask | None:
        llm = self.llm()
        if llm is None:
            return self.gaps.new_subject(avoid, language)
        now = self.now()
        for c in ranked(self.index):
            subject = f"{self.PREFIX}{c.note.id}"
            if subject in avoid or self.gaps.asked.rests(subject, now):
                continue
            self._topics[subject] = topic = topic_of(self.index, c)
            self._said[subject] = []
            written = self._written(llm, topic, (), language)
            return self._ask(subject, written)
        return None

    def follow_up(self, asked: Ask, answer: str, language: str = ENGLISH) -> Ask | None:
        if not asked.subject.startswith(self.PREFIX):
            return self.gaps.follow_up(asked, answer, language)
        llm, topic = self.llm(), self._topics.get(asked.subject)
        if llm is None or topic is None:
            return None
        said = self._said.setdefault(asked.subject, [])
        said.append((asked.text, answer))
        written = self._written(llm, topic, said, language)
        return self._ask(asked.subject, written) if written else None

    def answered(self, asked: Ask) -> None:
        if asked.subject.startswith(self.PREFIX):
            self.gaps.rest(asked.subject)  # asked about: other notes come first for a while
        else:
            self.gaps.answered(asked)

    def unanswered(self, asked: Ask) -> None:
        if not asked.subject.startswith(self.PREFIX):
            self.gaps.unanswered(asked)
            return
        self.gaps.asked.resting.pop(asked.subject, None)
        self.gaps.asked.save()
        said = self._said.get(asked.subject)
        if said and said[-1][0] == asked.text:
            said.pop()

    def rest(self, subject: str) -> None:
        self.gaps.rest(subject)

    def _written(self, llm: LlmClient, topic: Topic, said: Sequence[tuple[str, str]], language: str) -> str | None:
        written = QuestionWriter(llm, self.temperature).write(topic, said, language)
        return _specific(written, topic, self.replies(language))

    def _ask(self, subject: str, written: str | None) -> Ask:
        topic, note = self._topics[subject], subject.removeprefix(self.PREFIX)
        kind = _kind(topic.kind)
        if written:
            return Ask(subject, written, topic.title, kind, topic.title, note=note)
        plain = replies_for(ENGLISH)(PLAIN_QUESTION, name=topic.title)
        return Ask(subject, plain, topic.title, kind, topic.title, PLAIN_QUESTION, note)
