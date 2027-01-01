"""Interviewing by voice: starting and steering an interview, and filing each answer on the card it's about."""

from __future__ import annotations

import logging
from dataclasses import replace
from datetime import datetime, timedelta

from .answering import Reply
from .core.card import Card, CardDraft, EntityKind, answered_section
from .core.index import NoteRow
from .core.service import MemoryService
from .core.undo import signed
from .dialogue import FiledAnswer, Session, Turn
from .interview import Ask, Interview, QuestionSource
from .nlu.intents import Remember, Skip, StartInterview, StopInterview
from .noting import NoteTaker

log = logging.getLogger(__name__)

INTERVIEW_WAIT = timedelta(minutes=2)  # with no reply for this long, the interview ends quietly


class Interviewer:
    def __init__(self, memory: MemoryService, notes: NoteTaker, questions: QuestionSource | None, wait: timedelta):
        """`questions`: where its questions come from (None: it never has any)."""
        self.memory = memory
        self.notes = notes
        self.questions = questions
        self.wait = wait

    def end_if_quiet(self, session: Session, when: datetime) -> None:
        if session.interview and session.interview.gone_quiet(when, self.wait):
            log.info("interview ended: no reply")
            session.interview = None

    def steer(self, intent: StartInterview | Skip | StopInterview, session: Session) -> Reply:
        """Start it, move on to another subject, or stop."""
        match intent:
            case StartInterview():
                return self._start(session)
            case Skip():
                return self._skip(session)
            case StopInterview():
                session.interview = None
                return Reply(session.say("skipped"))

    def _start(self, session: Session) -> Reply:
        if session.interview is None and self.questions:
            session.interview = Interview.start(self.questions, session.language)
        if session.interview is None:
            return Reply(session.say("nothing_to_ask"))
        return Reply(session.interview.question.said(session.say))

    def _skip(self, session: Session) -> Reply:
        if session.interview is None:
            return Reply(session.say("nothing_to_skip"))
        following = self.leave_subject(session)
        return Reply(f"{session.say('skipped')} {following}" if session.interview else following)

    def leave_subject(self, session: Session) -> str:
        """Move on from what the open question is about: the next question, or that there is none."""
        if session.interview is None:
            return ""
        if (ask := session.interview.skip()) is None:
            session.interview = None
            return session.say("all_asked")
        return ask.said(session.say)

    def take_answer(self, memory: Remember, interview: Interview, turn: Turn) -> Reply:
        """Add the answer to the card it was asked about, then ask the next question (after any names)."""
        session, asked = turn.session, interview.question
        draft, matches = self.notes.draft(memory, turn, about=asked.about)
        filed = self._file(draft, asked, turn)
        session.last_answer, rel = filed, filed.card
        session.questions.extend(self.notes.questions(rel, matches))
        reply = session.say("saved_answer", topic=asked.topic_said(session.say))
        if interview.answered(memory.text) is None:
            session.interview = None
            reply = f"{reply} {session.say('all_asked')}"
        elif session.questions:
            session.asks_next = True  # names first
        else:
            reply = f"{reply} {interview.question.said(session.say)}"
        return session.reply(reply, rel)

    def _file(self, draft: CardDraft, asked: Ask, turn: Turn) -> FiledAnswer:
        """Add what was said to the card asked about: its page is made if there's none yet. If that card was deleted
        meanwhile, the answer becomes a card of its own."""
        question, day = asked.said(turn.say), turn.when.date().isoformat()

        named = {"people": draft.people, "places": draft.places, "topics": draft.topics}

        def add(card: Card) -> Card:
            return card.with_answer(question, draft.raw, day, named)

        message = signed(f"answer about {asked.about}", draft.device)
        if note := self.asked_about(asked):
            rel = note.path
            self.memory.edit_card(rel, add, message)
        elif asked.kind in (EntityKind.PERSON, EntityKind.PLACE):
            rel = self.memory.edit_page(EntityKind(asked.kind), asked.about, add, message)
        else:
            return FiledAnswer(self.notes.save(draft, turn), asked, "")
        turn.session.go(rel)
        return FiledAnswer(rel, asked, answered_section(question, draft.raw, day))

    def asked_about(self, asked: Ask) -> NoteRow | None:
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

    def keep_open(self, reply: Reply, turn: Turn) -> Reply:
        """While an interview goes on, every reply leaves its question open, for as long as it waits."""
        interview = turn.session.interview
        if interview is None:
            return reply
        interview.heard(turn.when)
        return replace(reply, asks=True, waits_s=self.wait.total_seconds())

    def after_undo(self, session: Session) -> Ask | None:
        """If what was undone was the last answer, its question, open again."""
        filed = session.last_answer
        if filed is None or session.interview is None or self._still_there(filed):
            return None
        session.last_answer, session.asks_next = None, False
        return session.interview.reopen()
