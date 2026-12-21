"""The conversation: what to do with each thing you say, and what to answer.

"Remember": the card is saved at once (saving is low-risk, and "undo" will cover mistakes), then uncertain or new
names are checked one question at a time (design §4, Confirmations). Each device has its own session, so a question
asked on the laptop is answered on the laptop.

A question is answered by the model from the top cards retrieval found, using only what they say; if none of them
answers, it says so. Without a model, the answer is the best card in your own words. Either way the reply carries the
ranked cards, so you can judge the matches.
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import replace
from datetime import date, datetime, timedelta

from .answering import Answers, Reply
from .core.card import Card, CardDraft, EntityKind, strip_wikilink
from .core.card import Link as CardLink
from .core.index import NoteRow
from .core.naming import norm_key
from .core.service import MemoryService, UndoError
from .dialogue import AddLink, DeleteNote, DoChange, FiledAnswer, GuessName, NewName, Question, Session
from .interview import Ask, Interview, QuestionSource
from .navigate import Navigator, is_page
from .nlu.intents import (
    AddPage,
    Back,
    Confirm,
    Delete,
    Fix,
    Follow,
    Guessed,
    IAm,
    Intent,
    InterviewAnswer,
    Link,
    NotAnAnswer,
    Open,
    Recall,
    Remember,
    Rename,
    Skip,
    StartInterview,
    StopInterview,
    Undo,
    Unknown,
    Wrong,
)
from .nlu.llm import LlmClient
from .nlu.names import Match, NameMatch, NameResolver, names_in
from .nlu.parser import Parser
from .nlu.when import resolve_when
from .phrasing import as_sentence, as_title, placeholder_title, sentence_end, spoken_answer, spoken_date
from .recall import Searcher

log = logging.getLogger(__name__)

NOT_FOUND = "I couldn't find {target}"
OPEN_FIRST = "Open or ask about a card first."
NO_LINK = "{title} has no link to {target}."
NOTHING_BEFORE = "There's nothing to go back to."
REMINDED = "reminded me"
HOW_TO_SAVE = 'I\'m not sure what you meant. To save something, start with "remember".'
NOTHING_TO_ASK = "I don't have anything to ask right now."
NOTHING_TO_SKIP = "There's no question to skip."
ALL_ASKED = "That's all I have to ask for now."
NO_ANSWER = "There's no answer to take back."
REFILED = "OK, it's an ordinary note now."
HOW_TO_FIX = 'To fix a card, open it and say "it was this, not that", or say "undo" to take back your last change.'
QUESTION = "## Question"
INTERVIEW_WAIT = timedelta(minutes=2)  # with no reply for this long, the interview ends quietly


def answer_to(draft: CardDraft, asked: Ask) -> CardDraft:
    """An answer's card: what you said, with the question it answers, linked to what it's about."""
    extra = f"{QUESTION}\n\n{asked.text}"
    match asked.kind:
        case "person":
            return replace(draft, extra=extra, people=list(dict.fromkeys([*draft.people, asked.about])))
        case "place":
            return replace(draft, extra=extra, places=list(dict.fromkeys([*draft.places, asked.about])))
        case _:
            return replace(draft, extra=extra, links=[*draft.links, CardLink(asked.about, asked.topic or None)])


def unfiled(card: Card, asked: Ask) -> Card:
    """The answer's card as an ordinary note: without its question, or a link to what it was asked about that it
    doesn't mention in its own words."""
    about = "" if norm_key(asked.about) in norm_key(card.raw) else norm_key(asked.about)  # you named it: it stays
    meta = dict(card.meta)
    for field in ("people", "places"):
        if isinstance(meta.get(field), list):
            kept = [v for v in meta[field] if norm_key(strip_wikilink(str(v))) != about]
            meta[field] = kept or None
    links = [ln for ln in card.links if norm_key(ln.target) != about]
    extra = re.sub(rf"{QUESTION}\s+{re.escape(asked.text)}", "", card.extra).strip()
    return replace(card, meta=meta, links=links, extra=extra)


def _offered(session: Session, name: str) -> bool:
    """A page for `name` is the question waiting for a yes or no."""
    q = session.questions[0] if session.questions else None
    return isinstance(q, NewName) and norm_key(q.name) == norm_key(as_title(name))


class _NoFocusError(Exception):
    """Nothing has been talked about yet, so "this" means nothing."""


class Assistant:
    def __init__(
        self,
        memory: MemoryService,
        parser: Parser,
        min_similarity: float = 0.6,
        *,
        questions: QuestionSource | None = None,
        interview_wait: timedelta = INTERVIEW_WAIT,
    ):
        self.memory = memory
        self.parser = parser
        self.questions = questions
        self.interview_wait = interview_wait
        self.searcher = Searcher(memory, min_similarity)
        self.answers = Answers(self.searcher, parser.llm)
        self.navigator = Navigator(memory, self.searcher)
        self.names = NameResolver(memory.index)
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    @property
    def llm(self) -> LlmClient | None:
        return self.parser.llm

    def use_llm(self, llm: LlmClient | None) -> None:
        """Switch language model (or to none) for understanding and answering alike."""
        self.parser.llm = llm
        self.answers.use_llm(llm)

    def use_min_similarity(self, value: float) -> None:
        """How close in meaning a card must be to count as found."""
        self.searcher.min_similarity = value

    def answer(self, question: str, spoken_at: datetime, when: str | None = None) -> Reply:
        """Answer a question from the vault. `when`: its time phrase, if known (found in the question otherwise)."""
        return self.answers.answer(question, spoken_at, when)

    def handle(self, text: str, device: str, spoken_at: datetime | None = None, *, language: str = "en") -> Reply:
        """What `device` said, in `language`, and the reply."""
        when = spoken_at or datetime.now().astimezone()
        answering, confirming = self._waiting_for_answer(device, when)
        intent = self.parser.parse(text, answering=answering, confirming=confirming, language=language)
        with self._lock:
            session = self._sessions.setdefault(device, Session())
            if isinstance(intent, Skip) and session.questions:
                intent = Confirm(yes=False)  # "skip" a name or link: no
            if isinstance(intent, AddPage) and not intent.me and _offered(session, intent.name):
                intent = Confirm(yes=True)  # "create a page for Zanele", just offered: yes
            if not isinstance(intent, Confirm) and session.questions:
                log.info("dropping %d open question(s) on %s", len(session.questions), device)
                session.questions.clear()
            saved = session.just_saved
            try:
                reply = self._act(intent, text, device, when, session)
            except _NoFocusError:
                reply = Reply(OPEN_FIRST)
            if session.just_saved == saved:  # nothing new was saved: "that's wrong" is about something else now
                session.just_saved = None
            return self._interviewing(reply, when, session)

    def _waiting_for_answer(self, device: str, when: datetime) -> tuple[str | None, bool]:
        """The interview question this device's next words may answer (none while a yes or no is waiting), and
        whether a yes or no is waiting."""
        with self._lock:
            session = self._sessions.setdefault(device, Session())
            if session.interview and session.interview.gone_quiet(when, self.interview_wait):
                log.info("interview on %s ended: no reply", device)
                session.interview = None
            if session.questions:
                return None, True
            return (session.interview.question.text if session.interview else None), False

    def _act(self, intent: Intent, text: str, device: str, when: datetime, session: Session) -> Reply:  # noqa: PLR0911, PLR0912 - one branch per intent
        match intent:
            case Remember():
                return self._remember(intent, text, device, when, session)
            case Recall():
                return self._recall(intent, when, session)
            case Confirm(yes=yes):
                return self._answer(yes, device, when, session)
            case Open(target=target):
                return self._open(target, when, session)
            case Follow(target=target):
                return self._follow(target, when, session)
            case Back():
                return self._back(when, session)
            case Link(target=target, reason=reason):
                return self._link(target, reason, when, session)
            case Undo():
                return self._undo(device, session)
            case Rename(title=title):
                return self._rename(title, device, session)
            case Fix(wrong=wrong, right=right):
                return self._fix(wrong, right, device, session)
            case Wrong():
                return self._wrong(device, session)
            case AddPage(name=name, kind=kind, me=me):
                reply = self._add_page(name, EntityKind(kind or EntityKind.TOPIC), device, session)
                return Reply(f"{reply.text} {self._i_am(name, device, session).text}", reply.card) if me else reply
            case IAm(name=name):
                return self._i_am(name, device, session)
            case StartInterview() | Skip() | StopInterview():
                return self._steer_interview(intent, session)
            case InterviewAnswer():
                return self._take_answer(intent, text, device, when, session)
            case NotAnAnswer():
                return self._not_an_answer(device, session)
            case Delete(target=target):
                return self._delete(target, when, session)
            case Guessed(intent=change):
                return self._guessed(change, device, session)
            case Unknown():
                return Reply(HOW_TO_SAVE)

    # ------------------------------------------------------------ remember
    def _remember(self, intent: Remember, said: str, device: str, when: datetime, session: Session) -> Reply:
        linked_to = session.focus if intent.link_to_focus else None
        draft, matches = self._draft(intent, said, device, when)
        rel = self._save(draft, when, session)
        if linked_to and (other := self._note(linked_to)):
            reason = intent.link_reason or REMINDED
            session.questions.append(AddLink(rel, draft.title, other.title, reason, new=True))
        session.questions.extend(self._questions(rel, matches))
        return self._with_next(f"Saved: {sentence_end(draft.title)}", session, rel)

    def _draft(self, intent: Remember, said: str, device: str, when: datetime) -> tuple[CardDraft, list[NameMatch]]:
        """A new card from what was said, and the names in it as matched against the vault."""
        people, places = intent.people, intent.places
        if not (people or places) and self.parser.llm is None:
            people, places = names_in(intent.text, self.memory.index.entities())
        matches = [self.names.resolve(n, EntityKind.PERSON) for n in people]
        matches += [self.names.resolve(n, EntityKind.PLACE) for n in places]

        named: dict[EntityKind, list[str]] = {EntityKind.PERSON: [], EntityKind.PLACE: []}
        for m in matches:
            named.setdefault(m.kind, []).append(m.name if m.status == Match.KNOWN else m.heard)
        occurred = resolve_when(intent.when, when, future=intent.type == "task") or when.date()
        draft = CardDraft(
            title=intent.title or placeholder_title(intent.text),
            summary=as_sentence(intent.text),
            raw=said.strip(),
            type=intent.type or "thought",
            occurred=occurred.isoformat(),
            people=list(dict.fromkeys(named[EntityKind.PERSON])),
            places=list(dict.fromkeys(named[EntityKind.PLACE])),
            tags=list(intent.tags),
            source="voice",
            device=device,
        )
        return draft, matches

    def _save(self, draft: CardDraft, when: datetime, session: Session) -> str:
        _, rel = self.memory.remember(draft, created=when)
        session.go(rel)
        session.just_saved = rel
        return rel

    @staticmethod
    def _questions(rel: str, matches: list[NameMatch]) -> list[Question]:
        guesses: list[Question] = [GuessName(rel, m.heard, m.name, m.kind) for m in matches if m.status == Match.MAYBE]
        new: list[Question] = [NewName(rel, m.name, m.kind) for m in matches if m.status == Match.NEW]
        return guesses + new

    # ------------------------------------------------------------ recall
    def _recall(self, intent: Recall, when: datetime, session: Session) -> Reply:
        reply = self.answer(intent.question, when, intent.when)
        if reply.card:
            session.go(reply.card)
        return reply

    # ------------------------------------------------------------ open, follow, back, link, undo
    def _focus(self, session: Session) -> NoteRow:
        """The card just talked about, for "this" and "that"."""
        focus = self._note(session.focus) if session.focus else None
        if focus is None:
            raise _NoFocusError
        return focus

    def _note(self, rel: str) -> NoteRow | None:
        note_id = self.memory.index.id_for_path(rel)
        return self.memory.index.get(note_id) if note_id else None

    def _show(self, note: NoteRow, today: date) -> str:
        """A card read out (title and what you said), or a page summed up (how many cards, and the latest)."""
        if not is_page(note):
            return f"{sentence_end(note.title)} {spoken_answer(note, today)}"
        cards = self.navigator.cards_about(note)
        if not cards:
            return f"{note.title}: no cards yet."
        latest = cards[0]
        on = f", on {spoken_date(date.fromisoformat(latest.day), today)}" if latest.day else ""
        count = f"{len(cards)} card{'s' if len(cards) != 1 else ''}"
        return f"{note.title}: {count}. Most recent, {latest.title}{on}."

    def _open(self, target: str, when: datetime, session: Session) -> Reply:
        note = self.navigator.find(target, when)
        if note is None:
            return Reply(NOT_FOUND.format(target=sentence_end(target)))
        session.go(note.path)
        return Reply(self._show(note, when.date()), note.path)

    def _follow(self, target: str, when: datetime, session: Session) -> Reply:
        focus = self._focus(session)
        link = self.navigator.follow(focus.path, target)
        if link is None or link.path is None or (note := self._note(link.path)) is None:
            return Reply(NO_LINK.format(title=focus.title, target=target))
        session.go(note.path)
        return Reply(self._show(note, when.date()), note.path)

    def _back(self, when: datetime, session: Session) -> Reply:
        while session.before:
            if note := self._note(session.before.pop()):  # skip cards undone or deleted since
                session.focus = note.path
                return Reply(self._show(note, when.date()), note.path)
        return Reply(NOTHING_BEFORE)

    def _link(self, target: str, reason: str | None, when: datetime, session: Session) -> Reply:
        focus = self._focus(session)
        other = self.navigator.find(target, when)
        if other is None or other.path == focus.path:
            return Reply(NOT_FOUND.format(target=sentence_end(target)))
        session.questions.append(AddLink(focus.path, focus.title, other.title, reason, new=False))
        return Reply(session.questions[0].ask(), focus.path, asks=True)

    def _undo(self, device: str, session: Session) -> Reply:
        try:
            what = self.memory.undo(device)
        except UndoError as e:
            return Reply(str(e))
        if session.focus and not self.memory.vault.abs(session.focus).exists():
            session.focus = session.before.pop() if session.before else None
        return Reply(f"Undone: {what}.", session.focus)

    def _wrong(self, device: str, session: Session) -> Reply:
        """ "That's wrong" just after a save takes it back; after anything else, how to fix a card."""
        saved = self._note(session.just_saved) if session.just_saved else None
        if saved is None:
            return Reply(HOW_TO_FIX)
        try:
            self.memory.undo(device)
        except UndoError as e:
            return Reply(str(e))
        if session.focus == saved.path:
            session.focus = session.before.pop() if session.before else None
        return Reply(f"OK, I took that back: {sentence_end(saved.title)}", session.focus)

    def _guessed(self, change: Undo | Wrong | Rename | Fix, device: str, session: Session) -> Reply:
        """The model read a change into what was said: name it and ask first (design §8.1)."""
        match change:
            case Undo():
                what = self.memory.last_change(device)
                if what is None:
                    return self._undo(device, session)  # says why there's nothing to undo
                card, question = session.focus, f"Undo {what}?"
            case Wrong():
                saved = self._note(session.just_saved) if session.just_saved else None
                if saved is None:
                    return Reply(HOW_TO_FIX)
                card, question = saved.path, f"Take back {saved.title}?"
            case Rename(title=title):
                focus = self._focus(session)
                card, question = focus.path, f"Rename {focus.title} to {as_title(title)}?"
            case Fix(wrong=wrong, right=right):
                focus = self._focus(session)
                card, question = focus.path, f"Change {wrong} to {right} on {focus.title}?"
        session.questions.append(DoChange(card, change, question))
        return Reply(question, card, asks=True)

    # ------------------------------------------------------------ delete
    def _delete(self, target: str | None, when: datetime, session: Session) -> Reply:
        """Ask before deleting the note being talked about, or the one named."""
        note = self._focus(session) if target is None else self.navigator.find(target, when)
        if note is None:
            return Reply(NOT_FOUND.format(target=sentence_end(target or "")))
        question = f"Delete {note.title}?"
        if is_page(note):
            question = f"Delete the page for {note.title}?"
            if n := len(self.navigator.cards_about(note)):
                cards = "1 card mentions" if n == 1 else f"{n} cards mention"
                question = f"{question} {cards} {note.title}; they'll keep the name."
        session.questions.append(DeleteNote(note.path, note.title, question))
        return Reply(question, note.path, asks=True)

    # ------------------------------------------------------------ pages
    def _add_page(self, name: str, kind: EntityKind, device: str, session: Session) -> Reply:
        name = as_title(name)
        if existing := [n for n in self.memory.index.resolve(name) if is_page(n)]:
            session.go(existing[0].path)
            return Reply(f"There's already a page for {existing[0].title}.", existing[0].path)
        rel = self.memory.add_entity(kind, name, device)
        session.go(rel)
        return Reply(f"Created a page for {name}.", rel)

    def _i_am(self, name: str, device: str, session: Session) -> Reply:
        name = as_title(name)
        rel = self.memory.set_me(name, device)
        session.go(rel)
        return Reply(f"Got it, you're {name}.", rel)

    # ------------------------------------------------------------ correct
    def _rename(self, title: str, device: str, session: Session) -> Reply:
        focus = self._focus(session)
        title = as_title(title)
        self.memory.edit_card(
            focus.path, lambda card: replace(card, title=title), f"correct title: {focus.title} -> {title} [{device}]"
        )
        return Reply(f"Renamed: {title}.", focus.path)

    def _fix(self, wrong: str, right: str, device: str, session: Session) -> Reply:
        focus = self._focus(session)
        new = {
            kind for kind in EntityKind if self.names.resolve(right, kind).status == Match.NEW
        }  # before it's on the card
        try:
            kinds = self.memory.correct(focus.path, wrong, right, f"correct: {wrong} -> {right} [{device}]")
        except ValueError:
            return Reply(f"{focus.title} doesn't say {wrong}.", focus.path)
        session.questions.extend(NewName(focus.path, right, kind) for kind in dict.fromkeys(kinds) if kind in new)
        return self._with_next(f"Fixed: {right}, not {wrong}.", session, focus.path)

    # ------------------------------------------------------------ interview
    def _steer_interview(self, intent: StartInterview | Skip | StopInterview, session: Session) -> Reply:
        match intent:
            case StartInterview():
                return self._start_interview(session)
            case Skip():
                return self._skip(session)
            case StopInterview():
                session.interview = None
                return Reply("OK.")

    def _start_interview(self, session: Session) -> Reply:
        if session.interview is None and self.questions:
            session.interview = Interview.start(self.questions)
        if session.interview is None:
            return Reply(NOTHING_TO_ASK)
        return self._ask(session.interview.question)

    def _skip(self, session: Session) -> Reply:
        if session.interview is None:
            return Reply(NOTHING_TO_SKIP)
        if (ask := session.interview.skip()) is None:
            session.interview = None
            return Reply(ALL_ASKED)
        return self._ask(ask, "OK.")

    def _take_answer(self, intent: InterviewAnswer, said: str, device: str, when: datetime, session: Session) -> Reply:
        """Save the answer as a new card about what was asked, then ask the next question (after any names)."""
        if session.interview is None:  # it ended meanwhile (another capture from this device)
            return self._remember(intent.memory, said, device, when, session)
        asked = session.interview.question
        draft, matches = self._draft(intent.memory, said, device, when)
        rel = self._save(answer_to(draft, asked), when, session)
        session.last_answer = FiledAnswer(rel, asked)
        session.questions.extend(self._questions(rel, matches))
        reply = f"Saved as your answer about {asked.topic or asked.about}."
        if session.interview.answered(intent.memory.text) is None:
            session.interview = None
            reply = f"{reply} {ALL_ASKED}"
        elif session.questions:
            session.asks_next = True  # names first
        else:
            reply = f"{reply} {session.interview.question.text}"
        return self._with_next(reply, session, rel)

    def _not_an_answer(self, device: str, session: Session) -> Reply:
        """File the last answer as an ordinary note, and ask its question again."""
        filed, session.last_answer = session.last_answer, None
        if filed is None or not self.memory.vault.abs(filed.card).exists():
            return Reply(NO_ANSWER)
        self.memory.edit_card(filed.card, lambda card: unfiled(card, filed.asked), f"not an answer [{device}]")
        session.asks_next = False
        again = session.interview.reopen() if session.interview else None
        return Reply(f"{REFILED} {again.text}" if again else REFILED, filed.card)

    @staticmethod
    def _ask(ask: Ask, said: str = "") -> Reply:
        return Reply(f"{said} {ask.text}".strip())

    def _interviewing(self, reply: Reply, when: datetime, session: Session) -> Reply:
        """While an interview goes on, every reply leaves its question open, for as long as it waits."""
        if session.interview is None:
            return reply
        session.interview.heard(when)
        return replace(reply, asks=True, waits_s=self.interview_wait.total_seconds())

    # ------------------------------------------------------------ answers
    def _answer(self, yes: bool, device: str, when: datetime, session: Session) -> Reply:
        if not session.questions:
            return Reply("There's nothing to confirm.")
        q = session.questions.popleft()
        match q:
            case GuessName() if yes:
                self.memory.edit_card(
                    q.card,
                    lambda card: card.rename_entity(q.heard, q.guess, (q.kind,)),
                    f"correct name: {q.heard} -> {q.guess} [{device}]",
                )
                said = f"Fixed: {q.guess}."
            case GuessName():
                session.questions.appendleft(NewName(q.card, q.heard, q.kind))
                return self._with_next("", session, q.card)
            case NewName() if yes:
                self.memory.add_entity(q.kind, q.name, device)
                said = f"Created a page for {q.name}."
            case NewName():
                said = "OK, no page."
            case AddLink() if yes:
                self.memory.add_link(q.card, CardLink(q.target, q.reason), f"link: {q.title} -> {q.target} [{device}]")
                said = f"Linked to {q.target}."
            case AddLink():
                said = "OK, not linked."
            case DoChange() if yes:
                if isinstance(q.change, Wrong):
                    session.just_saved = q.card  # what the question named, whatever was said since
                return self._act(q.change, "", device, when, session)
            case DoChange():
                said = "OK, I left it."
            case DeleteNote() if yes:
                self.memory.delete(q.card, f"delete: {q.title} [{device}]")
                session.forget(q.card)
                return self._with_next(f'Deleted {q.title}. Say "undo" to bring it back.', session, session.focus)
            case DeleteNote():
                said = "OK, I kept it."
        return self._with_next(said, session, q.card)

    @staticmethod
    def _with_next(said: str, session: Session, card: str | None) -> Reply:
        """The reply, with the next question: a yes-or-no question first, then the interview's next one."""
        if session.questions:
            said = f"{said} {session.questions[0].ask()}".strip()
        elif session.asks_next and session.interview:
            said = f"{said} {session.interview.question.text}".strip()
        if not session.questions:
            session.asks_next = False
        return Reply(said, card, asks=bool(session.questions))
