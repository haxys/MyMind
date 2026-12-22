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
import threading
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timedelta

from .answering import Answers, Reply
from .core.card import Card, CardDraft, EntityKind, answered_section
from .core.card import Link as CardLink
from .core.index import NoteRow
from .core.service import MemoryService
from .core.undo import UndoError, signed
from .dialogue import AddLink, DeleteNote, DoChange, FiledAnswer, GuessName, NewName, Question, Session
from .interview import Ask, Interview, QuestionSource
from .navigate import Navigator, is_page
from .nlu.intents import (
    Confirm,
    Delete,
    Guessed,
    Intent,
    InterviewAnswer,
    Recall,
    Remember,
    Skip,
    StartInterview,
    StopInterview,
    Undo,
    Unknown,
)
from .nlu.llm import KnowsYou, LlmClient
from .nlu.names import Match, NameMatch, NameResolver, names_in
from .nlu.parser import Parser
from .nlu.when import resolve_when
from .phrasing import as_sentence, change_said, placeholder_title, sentence_end
from .recall import Searcher
from .saying import Replies, replies_for

log = logging.getLogger(__name__)

INTERVIEW_WAIT = timedelta(minutes=2)  # with no reply for this long, the interview ends quietly
FRESH = timedelta(minutes=5)  # a change older than this is named, and asked about, before it is undone


class Assistant:
    def __init__(  # noqa: PLR0913 - its parts
        self,
        memory: MemoryService,
        parser: Parser,
        min_similarity: float = 0.6,
        *,
        questions: QuestionSource | None = None,
        interview_wait: timedelta = INTERVIEW_WAIT,
        replies: Callable[[str], Replies] = replies_for,
        answer_temperature: float = 0.0,
    ):
        """`replies`: what is said in a language ("en"); `answer_temperature`: how freely the model words answers."""
        self.memory = memory
        self.replies = replies
        self.parser = parser
        self.parser.llm = self._knowing_you(parser.llm)
        self.questions = questions
        self.interview_wait = interview_wait
        self.searcher = Searcher(memory, min_similarity)
        self.answers = Answers(self.searcher, parser.llm, answer_temperature)
        self.navigator = Navigator(memory, self.searcher)
        self.names = NameResolver(memory.index)
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    @property
    def llm(self) -> LlmClient | None:
        return self.parser.llm

    def use_llm(self, llm: LlmClient | None) -> None:
        """Switch language model (or to none) for understanding and answering alike."""
        self.parser.llm = self._knowing_you(llm)
        self.answers.use_llm(self.parser.llm)

    def _knowing_you(self, llm: LlmClient | None) -> LlmClient | None:
        return KnowsYou(llm, self._your_name) if llm else None

    def _your_name(self) -> str | None:
        """The title of your About Me page, once it's your name."""
        me = self.memory.index.me()
        return me[0].title if me and me[0].title != self.replies("en")("about_me_title") else None

    def use_min_similarity(self, value: float) -> None:
        """How close in meaning a card must be to count as found."""
        self.searcher.min_similarity = value

    def answer(self, question: str, spoken_at: datetime, when: str | None = None, *, language: str = "en") -> Reply:
        """Answer a question from the vault, in `language`, and nothing else: whatever its words, nothing is saved or
        changed. `when`: its time phrase, if known (found in the question otherwise)."""
        return self.answers.answer(question, spoken_at, when, self.replies(language), language)

    def handle(self, text: str, device: str, spoken_at: datetime | None = None, *, language: str = "en") -> Reply:
        """What `device` said, in `language`, and the reply."""
        when = spoken_at or datetime.now().astimezone()
        answering, confirming = self._waiting_for_answer(device, when)
        intent = self.parser.parse(text, answering=answering, confirming=confirming, language=language)
        with self._lock:
            session = self._sessions.setdefault(device, Session())
            session.language, session.say = language, self.replies(language)
            if isinstance(intent, Skip) and session.questions:
                intent = Confirm(yes=False)  # "skip" a name or link: no
            if not isinstance(intent, Confirm) and session.questions:
                log.info("dropping %d open question(s) on %s", len(session.questions), device)
                session.questions.clear()
            reply = self._act(intent, text, device, when, session)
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
            return (session.interview.question.said(session.say) if session.interview else None), False

    def _act(self, intent: Intent, text: str, device: str, when: datetime, session: Session) -> Reply:  # noqa: PLR0911 - one branch per intent
        match intent:
            case Remember():
                return self._remember(intent, text, device, when, session)
            case Recall():
                return self._recall(intent, when, session)
            case Confirm(yes=yes):
                return self._answer(yes, device, when, session)
            case Undo():
                return self._undo(device, session, when)
            case StartInterview() | Skip() | StopInterview():
                return self._steer_interview(intent, session)
            case InterviewAnswer():
                return self._take_answer(intent, text, device, when, session)
            case Delete(target=target):
                return self._delete(target, when, session)
            case Guessed(intent=change):
                return self._guessed(change, device, session)
            case Unknown():
                return Reply(session.say("not_sure"))

    # ------------------------------------------------------------ remember
    def _remember(self, intent: Remember, said: str, device: str, when: datetime, session: Session) -> Reply:
        linked_to = session.focus if intent.link_to_focus else None
        draft, matches = self._draft(intent, said, device, when, session.language)
        rel = self._save(self._about_you(draft, intent, device, session), when, session)
        if linked_to and (other := self._note(linked_to)):
            reason = intent.link_reason or session.say("reminded_me")
            session.questions.append(AddLink(rel, draft.title, other.title, reason))
        session.questions.extend(self._questions(rel, matches))
        return self._with_next(session.say("saved", title=sentence_end(draft.title)), session, rel)

    def _draft(  # noqa: PLR0913 - what was said, and where, when and in what conversation
        self, intent: Remember, said: str, device: str, when: datetime, language: str, *, about: str | None = None
    ) -> tuple[CardDraft, list[NameMatch]]:
        """A new card from what was said, and the names in it as matched against the vault. `about`: the subject of
        the interview question it answers, if it does."""
        people, places = intent.people, intent.places
        if not (people or places) and self.parser.llm is None:
            people, places = names_in(intent.text, self.memory.index.entities())
        matches = [self.names.resolve(n, EntityKind.PERSON, about) for n in people]
        matches += [self.names.resolve(n, EntityKind.PLACE) for n in places]
        matches += [self.names.resolve(n, EntityKind.TOPIC) for n in intent.events]

        named: dict[EntityKind, list[str]] = {EntityKind.PERSON: [], EntityKind.PLACE: [], EntityKind.TOPIC: []}
        for m in matches:
            named.setdefault(m.kind, []).append(m.name if m.status == Match.KNOWN else m.heard)
        occurred = resolve_when(intent.when, when, future=intent.type == "task", language=language) or when.date()
        draft = CardDraft(
            title=intent.title or placeholder_title(intent.text),
            summary=as_sentence(intent.text),
            raw=said.strip(),
            type=intent.type or "thought",
            occurred=occurred.isoformat(),
            people=list(dict.fromkeys(named[EntityKind.PERSON])),
            places=list(dict.fromkeys(named[EntityKind.PLACE])),
            topics=list(dict.fromkeys(named[EntityKind.TOPIC])),
            tags=list(intent.tags),
            source="voice",
            device=device,
        )
        return draft, matches

    def _about_you(self, draft: CardDraft, intent: Remember, device: str, session: Session) -> CardDraft:
        """Something about you is linked to your About Me page, made the first time it's needed (design §8.2)."""
        if not intent.about_me:
            return draft
        page = self._note(self.memory.about_me(session.say("about_me_title"), device))
        name = page.title if page else session.say("about_me_title")
        return replace(draft, people=list(dict.fromkeys([*draft.people, name])))

    def _save(self, draft: CardDraft, when: datetime, session: Session) -> str:
        _, rel = self.memory.remember(draft, created=when)
        session.go(rel)
        return rel

    @staticmethod
    def _questions(rel: str, matches: list[NameMatch]) -> list[Question]:
        guesses: list[Question] = [
            GuessName(rel, m.heard, m.name, m.kind, m.others) for m in matches if m.status == Match.MAYBE
        ]
        new: list[Question] = [NewName(rel, m.name, m.kind) for m in matches if m.status == Match.NEW]
        return guesses + new

    # ------------------------------------------------------------ recall
    def _recall(self, intent: Recall, when: datetime, session: Session) -> Reply:
        reply = self.answers.answer(intent.question, when, intent.when, session.say, session.language)
        if reply.card:
            session.go(reply.card)
        return reply

    # ------------------------------------------------------------ open, follow, back, link, undo
    def _note(self, rel: str) -> NoteRow | None:
        note_id = self.memory.index.id_for_path(rel)
        return self.memory.index.get(note_id) if note_id else None

    def _undo(self, device: str, session: Session, when: datetime | None = None) -> Reply:
        """Undo this device's latest change; if it isn't fresh (said `when`), name it and ask first (design §8.2)."""
        change = self.memory.last_change(device) if when else None
        if change and when and when - change.at > FRESH:
            return self._guessed(Undo(), device, session)
        try:
            what = self.memory.undo(device)
        except UndoError as e:
            return Reply(session.say(e.why))
        if session.focus and not self.memory.vault.abs(session.focus).exists():
            session.focus = None
        said = session.say("undone", what=change_said(what, session.say))
        filed = session.last_answer
        if filed and session.interview and not self._still_there(filed):  # it was an answer: ask again
            session.last_answer, session.asks_next = None, False
            if again := session.interview.reopen():
                said = f"{said} {again.said(session.say)}"
        return Reply(said, session.focus)

    def _guessed(self, change: Undo, device: str, session: Session) -> Reply:
        """An undo to ask about first, naming what it would take back (design §8.1, §8.2)."""
        last = self.memory.last_change(device)
        if last is None:
            return self._undo(device, session)  # says why there's nothing to undo
        card, question = session.focus, session.say("ask_undo", what=change_said(last, session.say))
        session.questions.append(DoChange(card, change, question))
        return Reply(question, card, asks=True)

    # ------------------------------------------------------------ delete
    def _delete(self, target: str | None, when: datetime, session: Session) -> Reply:
        """Ask before deleting the note named; with no name, ask for one (design §8.2)."""
        if target is None:
            return Reply(session.say("delete_which"))
        note = self.navigator.find(target, when)
        if note is None:
            return Reply(session.say("not_found", target=sentence_end(target)))
        question = session.say("ask_delete", title=note.title)
        if is_page(note):
            question = session.say("ask_delete_page", title=note.title)
            if n := len(self.navigator.cards_about(note)):
                question = f"{question} {session.say.count('cards_mention', n, title=note.title)}"
        session.questions.append(DeleteNote(note.path, note.title, question))
        return Reply(question, note.path, asks=True)

    # ------------------------------------------------------------ interview
    def _steer_interview(self, intent: StartInterview | Skip | StopInterview, session: Session) -> Reply:
        match intent:
            case StartInterview():
                return self._start_interview(session)
            case Skip():
                return self._skip(session)
            case StopInterview():
                session.interview = None
                return Reply(session.say("skipped"))

    def _start_interview(self, session: Session) -> Reply:
        if session.interview is None and self.questions:
            session.interview = Interview.start(self.questions, session.language)
        if session.interview is None:
            return Reply(session.say("nothing_to_ask"))
        return self._ask(session.interview.question, session.say)

    def _skip(self, session: Session) -> Reply:
        if session.interview is None:
            return Reply(session.say("nothing_to_skip"))
        if (ask := session.interview.skip()) is None:
            session.interview = None
            return Reply(session.say("all_asked"))
        return self._ask(ask, session.say, session.say("skipped"))

    def _take_answer(self, intent: InterviewAnswer, said: str, device: str, when: datetime, session: Session) -> Reply:
        """Add the answer to the card it was asked about, then ask the next question (after any names)."""
        if session.interview is None:  # it ended meanwhile (another capture from this device)
            return self._remember(intent.memory, said, device, when, session)
        asked = session.interview.question
        draft, matches = self._draft(intent.memory, said, device, when, session.language, about=asked.about)
        filed = self._file_answer(self._about_you(draft, intent.memory, device, session), asked, when, session)
        session.last_answer, rel = filed, filed.card
        session.questions.extend(self._questions(rel, matches))
        reply = session.say("saved_answer", topic=asked.topic_said(session.say))
        if session.interview.answered(intent.memory.text) is None:
            session.interview = None
            reply = f"{reply} {session.say('all_asked')}"
        elif session.questions:
            session.asks_next = True  # names first
        else:
            reply = f"{reply} {session.interview.question.said(session.say)}"
        return self._with_next(reply, session, rel)

    def _file_answer(self, draft: CardDraft, asked: Ask, when: datetime, session: Session) -> FiledAnswer:
        """Add what was said to the card asked about: its page is made if there's none yet. If that card was deleted
        meanwhile, the answer becomes a card of its own."""
        question, day = asked.said(session.say), when.date().isoformat()

        named = {"people": draft.people, "places": draft.places, "topics": draft.topics}

        def add(card: Card) -> Card:
            return card.with_answer(question, draft.raw, day, named)

        message = signed(f"answer about {asked.about}", draft.device)
        if note := self._asked_about(asked):
            rel = note.path
            self.memory.edit_card(rel, add, message)
        elif asked.kind in (EntityKind.PERSON, EntityKind.PLACE):
            rel = self.memory.edit_page(EntityKind(asked.kind), asked.about, add, message)
        else:
            return FiledAnswer(self._save(draft, when, session), asked, "")
        session.go(rel)
        return FiledAnswer(rel, asked, answered_section(question, draft.raw, day))

    def _asked_about(self, asked: Ask) -> NoteRow | None:
        """The note a question was about, as it is now."""
        if asked.note and (note := self.memory.index.get(asked.note)):
            return note
        named = self.memory.index.resolve(asked.about)
        if asked.kind in (EntityKind.PERSON, EntityKind.PLACE):
            named = [n for n in named if n.type == asked.kind]
        return named[0] if named else None

    def _still_there(self, filed: FiledAnswer) -> bool:
        path = self.memory.vault.abs(filed.card)
        return path.exists() and filed.section in self.memory.vault.read(filed.card)

    @staticmethod
    def _ask(ask: Ask, say: Replies, said: str = "") -> Reply:
        return Reply(f"{said} {ask.said(say)}".strip())

    def _interviewing(self, reply: Reply, when: datetime, session: Session) -> Reply:
        """While an interview goes on, every reply leaves its question open, for as long as it waits."""
        if session.interview is None:
            return reply
        session.interview.heard(when)
        return replace(reply, asks=True, waits_s=self.interview_wait.total_seconds())

    # ------------------------------------------------------------ answers
    def _answer(self, yes: bool, device: str, when: datetime, session: Session) -> Reply:
        if not session.questions:
            return Reply(session.say("nothing_to_confirm"))
        q = session.questions.popleft()
        match q:
            case GuessName() if yes:
                self.memory.edit_card(
                    q.card,
                    lambda card: card.rename_entity(q.heard, q.guess, (q.kind,)),
                    signed(f"correct name: {q.heard} -> {q.guess}", device),
                )
                said = session.say("fixed_name", name=q.guess)
            case GuessName():
                again = replace(q, guess=q.others[0], others=q.others[1:]) if q.others else None
                session.questions.appendleft(again or NewName(q.card, q.heard, q.kind))
                return self._with_next("", session, q.card)
            case NewName() if yes:
                self.memory.add_entity(q.kind, q.name, device)
                said = session.say("page_created", name=q.name)
            case NewName():
                said = session.say("no_page")
            case AddLink() if yes:
                message = signed(f"link: {q.title} -> {q.target}", device)
                self.memory.add_link(q.card, CardLink(q.target, q.reason), message)
                said = session.say("linked", target=q.target)
            case AddLink():
                said = session.say("not_linked")
            case DoChange(change=Undo()) if yes:
                return self._undo(device, session)
            case DoChange() if yes:
                return self._act(q.change, "", device, when, session)
            case DoChange():
                said = session.say("left_it")
            case DeleteNote() if yes:
                self.memory.delete(q.card, signed(f"delete: {q.title}", device))
                session.forget(q.card)
                return self._with_next(session.say("deleted", title=q.title), session, session.focus)
            case DeleteNote():
                said = session.say("kept_it")
        return self._with_next(said, session, q.card)

    @staticmethod
    def _with_next(said: str, session: Session, card: str | None) -> Reply:
        """The reply, with the next question: a yes-or-no question first, then the interview's next one."""
        if session.questions:
            said = f"{said} {session.questions[0].ask(session.say)}".strip()
        elif session.asks_next and session.interview:
            said = f"{said} {session.interview.question.said(session.say)}".strip()
        if not session.questions:
            session.asks_next = False
        return Reply(said, card, asks=bool(session.questions))
