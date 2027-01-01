"""The conversation: what to do with each thing you say, and what to answer.

"Remember": the card is saved at once (saving is low-risk, and "undo" will cover mistakes), then uncertain or new
names are checked one question at a time (design §4, Confirmations). Each device has its own session, so a question
asked on the laptop is answered on the laptop.

A question is answered as you ("I"), by the model from the top cards retrieval found, using only what they say; if
none of them answers, it says so. Without a model, the answer is the best card in your own words. Either way the
reply carries the ranked cards, so you can judge the matches.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timedelta

from .answering import HOW_MODEL, Answers, Earlier, Meanwhile, Reply, quietly, your_name
from .config import EmbedConfig
from .core.card import TASK, TaskState
from .core.card import Link as CardLink
from .core.service import MemoryService
from .core.undo import UndoError, signed
from .dialogue import (
    AddLink,
    DeleteNote,
    DoChange,
    FinishTask,
    GuessName,
    KeepNoteQuiet,
    MoreTasks,
    NewName,
    OldTask,
    Session,
    SortTasks,
    Turn,
)
from .interview import QuestionSource
from .interviewing import INTERVIEW_WAIT, Interviewer
from .navigate import Navigator
from .nlu.intents import (
    Confirm,
    Delete,
    Guessed,
    Intent,
    InterviewAnswer,
    KeepQuiet,
    Recall,
    Remember,
    Replay,
    Skip,
    StartInterview,
    StopInterview,
    Undo,
    Unknown,
    Wrong,
)
from .nlu.llm import KnowsYou, LlmClient
from .nlu.names import names_in
from .nlu.parser import Parser
from .noting import NoteTaker
from .phrasing import change_said, sentence_end
from .quieting import Quieter
from .recall import Searcher
from .replaying import Replayer
from .saying import Replies, replies_for
from .tasks import AT_ONCE, Tasks, old_task_asked, task_said, tasks_said

log = logging.getLogger(__name__)

FRESH = timedelta(minutes=5)  # a change older than this is named, and asked about, before it is undone
SAID_BACK = 3  # as many words, at most, are said back when they weren't understood


class Assistant:
    def __init__(  # noqa: PLR0913 - its parts
        self,
        memory: MemoryService,
        parser: Parser,
        min_similarity: float = EmbedConfig.min_similarity,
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
        self.searcher = Searcher(memory, min_similarity)
        self.answers = Answers(self.searcher, parser.llm, answer_temperature)
        self.parser.llm = self._knowing_you(parser.llm)
        self.tasks = Tasks(memory.index)
        self.navigator = Navigator(memory, self.searcher)
        self.notes = NoteTaker(memory, has_model=lambda: self.parser.llm is not None)
        self.interviewer = Interviewer(memory, self.notes, questions, interview_wait)
        self.replayer = Replayer(
            memory, self.searcher, interview_wait, lambda said, language: parser.phrasebook(language).summary_of(said)
        )
        self.quieter = Quieter(memory, self.navigator, self.interviewer, FRESH)
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    @property
    def llm(self) -> LlmClient | None:
        return self.parser.llm

    def use_llm(self, llm: LlmClient | None) -> None:
        """Switch language model (or to none) for understanding and answering alike."""
        self.parser.llm = self._knowing_you(llm)
        self.answers.use_llm(llm)  # it answers as you, so it isn't told it's helping you

    def _knowing_you(self, llm: LlmClient | None) -> LlmClient | None:
        return KnowsYou(llm, self._your_name) if llm else None

    def _your_name(self) -> str | None:
        return your_name(self.memory.index)

    def use_min_similarity(self, value: float) -> None:
        """How close in meaning a card must be to count as found."""
        self.searcher.min_similarity = value

    def answer(self, question: str, spoken_at: datetime, when: str | None = None, *, language: str = "en") -> Reply:
        """Answer a question from the vault, in `language`, and nothing else: whatever its words, nothing is saved or
        changed. `when`: its time phrase, if known (found in the question otherwise)."""
        return self.answers.answer(question, spoken_at, when, self.replies(language), language)

    def handle(
        self,
        text: str,
        device: str,
        spoken_at: datetime | None = None,
        *,
        language: str = "en",
        meanwhile: Meanwhile = quietly,
    ) -> Reply:
        """What `device` said, in `language`, and the reply. `meanwhile`: says something at once, when the reply will
        take a while."""
        when = spoken_at or datetime.now().astimezone()
        answering, confirming, replaying = self._waiting_for_answer(device, when)
        intent = self.parser.parse(
            text, answering=answering, confirming=confirming, replaying=replaying, language=language
        )
        with self._lock:
            session = self._sessions.setdefault(device, Session())
            session.language, session.say = language, self.replies(language)
            turn = Turn(text, device, when, session, session.heard_at, session.lately(when), meanwhile)
            session.heard_at = when
            if isinstance(intent, Skip) and session.questions:
                if isinstance(session.questions[0], OldTask):
                    session.questions.popleft()
                    return self.interviewer.keep_open(self._next_old_task(session, session.say("skipped")), turn)
                intent = Confirm(yes=False)  # "skip" a name or link: no
            if not isinstance(intent, Confirm | Unknown) and session.questions:
                log.info("dropping %d open question(s) on %s", len(session.questions), device)
                session.questions.clear()
            if not isinstance(intent, Recall | Unknown):  # something misheard doesn't end the follow-ups
                session.asked = None
            return self._keep_open(self._act(intent, turn), turn)

    def _keep_open(self, reply: Reply, turn: Turn) -> Reply:
        """What goes on, goes on waiting: a replay for its next note, an interview for its answer."""
        session = turn.session
        if session.questions:
            session.replay = None  # a yes or no is now about something else
        if session.replay:
            session.replay.heard_at = turn.when
            return replace(reply, asks=True, waits_s=self.replayer.wait.total_seconds())
        return self.interviewer.keep_open(reply, turn)

    def _waiting_for_answer(self, device: str, when: datetime) -> tuple[str | None, bool, bool]:
        """The interview question this device's next words may answer (none while a yes or no is waiting), whether a
        yes or no is waiting, and whether the next note of a replay is."""
        with self._lock:
            session = self._sessions.setdefault(device, Session())
            self.interviewer.end_if_quiet(session, when)
            self.replayer.end_if_quiet(session, when)
            if session.questions:
                return None, True, False
            asked = session.interview.question.said(session.say) if session.interview else None
            return asked, False, session.replay is not None

    def _act(self, intent: Intent, turn: Turn) -> Reply:  # noqa: PLR0911, PLR0912 - one branch per intent
        session, added = turn.session, turn.session.added
        if not isinstance(intent, Confirm | Skip | StopInterview | Unknown):  # a yes or no says for itself
            session.added = isinstance(intent, Remember | InterviewAnswer)
        if session.replay:
            if isinstance(intent, Confirm | Skip | StopInterview):
                return self._steer_replay(intent, turn)
            if not isinstance(intent, KeepQuiet | Guessed | Unknown):
                session.replay = None
        match intent:
            case Remember():
                return self._remember(intent, turn)
            case Recall():
                return self._recall(intent, turn)
            case Confirm(yes=yes):
                return self._answer(yes, turn)
            case Undo():
                return self._undo(turn)
            case Wrong() | Guessed(intent=Wrong()) if not added:  # never an earlier note, which isn't what was wrong
                return Reply(session.say("nothing_removed"))
            case Wrong():
                return self._undo(turn)
            case StartInterview() | Skip() | StopInterview():
                return self.interviewer.steer(intent, session)
            case InterviewAnswer(memory=memory):
                if session.interview is None:  # it ended meanwhile (another capture from this device)
                    return self._remember(memory, turn)
                return self.interviewer.take_answer(memory, session.interview, turn)
            case Delete(target=target):
                return self._delete(target, turn)
            case KeepQuiet(target=target):
                return self._keep_quiet(target, turn, sure=True)
            case Guessed(intent=KeepQuiet(target=target)):
                return self._keep_quiet(target, turn, sure=False)
            case Replay():
                return self.replayer.start(intent, turn)
            case Guessed():
                session.replay = None
                return self._guessed(turn)
            case Unknown():
                return self._not_understood(turn)

    def _not_understood(self, turn: Turn) -> Reply:
        """A yes or no that was misheard leaves its question open. A few words are said back, so you can tell whether
        you were misheard or misunderstood."""
        session, heard = turn.session, turn.said.strip().rstrip(".!?,…")
        short = len(heard.split()) <= SAID_BACK
        if not session.questions:
            return Reply(session.say("heard_unsure", heard=heard) if short else session.say("not_sure"))
        question = session.questions[0].ask(session.say)
        said = session.say("heard_then_ask", heard=heard, question=question) if short else question
        return Reply(said, session.focus, asks=True)

    # ------------------------------------------------------------ remember
    def _remember(self, intent: Remember, turn: Turn) -> Reply:
        session = turn.session
        linked_to = session.focus if intent.link_to_focus else None
        draft, matches = self.notes.draft(intent, turn)
        rel = self.notes.save(draft, turn)
        if linked_to and (other := self.memory.index.at(linked_to)):
            reason = intent.link_reason or session.say("reminded_me")
            session.questions.append(AddLink(rel, draft.title, other.title, reason))
        session.questions.extend(self.notes.questions(rel, matches))
        if self.llm and draft.type != TASK and (task := self.tasks.done_by(intent.text, self.llm)):
            today = turn.when.date().isoformat()
            session.questions.append(FinishTask(task.path, task.title, min(draft.occurred or today, today)))
        return session.reply(session.say("saved", title=sentence_end(draft.title)), rel)

    # ------------------------------------------------------------ recall
    def _recall(self, intent: Recall, turn: Turn) -> Reply:
        session = turn.session
        reply = self.answers.answer(
            intent.question,
            turn.when,
            intent.when,
            turn.say,
            turn.language,
            turn.earlier,
            turn.meanwhile,
            tasks_at_once=AT_ONCE,
        )
        reply = self._reminding(reply, turn)
        session.asked, session.asked_at = Earlier(reply.asked, reply.text, reply.used), turn.when
        if reply.card:
            session.go(reply.card)
        if reply.more:
            session.questions.append(MoreTasks(reply.more))
        if reply.unknown:
            session.questions.append(SortTasks(reply.unknown))
        if session.questions:
            return replace(session.reply(reply.text, reply.card), matches=reply.matches, how=reply.how)
        return reply

    def _reminding(self, reply: Reply, turn: Turn) -> Reply:
        """An answer about someone, ending with the first thing still to do for them: one at most, and none that was
        already mentioned today, that the answer comes from or that's not to be brought up."""
        if reply.how != HOW_MODEL:
            return reply
        people, _ = names_in(reply.asked, self.memory.index.entities())
        if not people:
            return reply
        today, reminded = turn.when.date(), turn.session.reminded
        quiet = self.memory.index.kept_quiet()
        task = next((t for t in self.tasks.still_open(people) if t.id not in quiet), None)
        if task is None or task.path in reply.used or reminded.get(task.path) == today:
            return reply
        reminded[task.path] = today
        said = turn.say("also_to_do", said=reply.text, task=task_said(task, today, turn.say))
        return replace(reply, text=said, used=(*reply.used, task.path))

    # ------------------------------------------------------------ hearing notes again, or not
    def _steer_replay(self, intent: Confirm | Skip | StopInterview, turn: Turn) -> Reply:
        if isinstance(intent, Skip) or (isinstance(intent, Confirm) and intent.yes):
            return self.replayer.go_on(turn)
        turn.session.replay = None
        return Reply(turn.say("skipped"))

    def _keep_quiet(self, target: str | None, turn: Turn, *, sure: bool) -> Reply:
        reply = self.quieter.keep(target, turn, sure=sure)
        return reply if reply.asks else replace(reply, text=self.replayer.then_next(reply.text, turn.session))

    # ------------------------------------------------------------ undo
    def _undo(self, turn: Turn, *, confirmed: bool = False) -> Reply:
        """Undo this device's latest change; if it isn't fresh, name it and ask first (design §8.2)."""
        session = turn.session
        if not confirmed and (change := self.memory.last_change(turn.device)) and turn.when - change.at > FRESH:
            return self._guessed(turn)
        try:
            what = self.memory.undo(turn.device)
        except UndoError as e:
            return Reply(session.say(e.why))
        if session.focus and not self.memory.vault.abs(session.focus).exists():
            session.focus = None
        said = session.say("undone", what=change_said(what, session.say))
        if again := self.interviewer.after_undo(session):  # it was an answer: ask again
            said = f"{said} {again.said(session.say)}"
        return Reply(said, session.focus)

    def _guessed(self, turn: Turn) -> Reply:
        """An undo to ask about first, naming what it would take back (design §8.1, §8.2)."""
        session, last = turn.session, self.memory.last_change(turn.device)
        if last is None:
            return self._undo(turn, confirmed=True)  # says why there's nothing to undo
        card, question = session.focus, session.say("ask_undo", what=change_said(last, session.say))
        session.questions.append(DoChange(card, question))
        return Reply(question, card, asks=True)

    # ------------------------------------------------------------ delete
    def _delete(self, target: str | None, turn: Turn) -> Reply:
        """Ask before deleting the note named; with no name, ask for one (design §8.2)."""
        session = turn.session
        if target is None:
            return Reply(session.say("delete_which"))
        note = self.navigator.find(target, turn.when)
        if note is None:
            return Reply(session.say("not_found", target=sentence_end(target)))
        question = session.say("ask_delete", title=note.title)
        if note.is_page:
            question = session.say("ask_delete_page", title=note.title)
            if n := len(self.navigator.cards_about(note)):
                question = f"{question} {session.say.count('cards_mention', n, title=note.title)}"
        session.questions.append(DeleteNote(note.path, note.title, question))
        return Reply(question, note.path, asks=True)

    # ------------------------------------------------------------ answers
    def _answer(self, yes: bool, turn: Turn) -> Reply:  # noqa: PLR0911, PLR0912 - a yes and a no for each question
        session, device = turn.session, turn.device
        if not session.questions:
            return Reply(session.say("nothing_to_confirm"))
        q = session.questions.popleft()
        if yes or isinstance(
            q, DoChange | DeleteNote | KeepNoteQuiet | OldTask
        ):  # a no to a name or link leaves the card just added
            session.added = isinstance(q, OldTask) or (yes and not isinstance(q, DoChange | MoreTasks | SortTasks))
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
                return session.reply("", q.card)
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
            case DoChange() if yes:
                return self._undo(turn, confirmed=True)
            case DoChange():
                said = session.say("left_it")
            case KeepNoteQuiet() if yes:
                said = self.quieter.quieten(q.card, session, device)
            case KeepNoteQuiet():
                said = session.say("left_it")
            case DeleteNote() if yes:
                self.memory.delete(q.card, signed(f"delete: {q.title}", device))
                session.forget(q.card)
                return session.reply(session.say("deleted", title=q.title), session.focus)
            case DeleteNote():
                said = session.say("kept_it")
            case FinishTask() if yes:
                self.memory.edit_card(q.card, lambda card: card.finished(q.day), signed(f"done: {q.title}", device))
                said = session.say("task_done", task=q.title)
            case FinishTask():
                said = session.say("task_not_done")
            case MoreTasks() if yes:
                return self._more_tasks(q.cards, turn)
            case OldTask():
                return self._sort(q, yes, turn)
            case SortTasks() if yes:
                today = turn.when.date()
                old = self.tasks.unknown()
                session.questions.extend(OldTask(n.path, n.title, old_task_asked(n, today, turn.say)) for n in old)
                return session.reply(session.say("sorting"), session.focus)
            case MoreTasks() | SortTasks():
                session.questions.clear()
                return session.reply(session.say("skipped"), session.focus)
        return session.reply(said, q.card)

    def _more_tasks(self, cards: tuple[str, ...], turn: Turn) -> Reply:
        """The next few things to do, and whether to go on if there are more."""
        session = turn.session
        read = [note for path in cards[:AT_ONCE] if (note := self.memory.index.at(path))]
        if rest := cards[AT_ONCE:]:
            session.questions.appendleft(MoreTasks(rest))
        return session.reply(tasks_said(read, turn.when.date(), turn.say), session.focus)

    def _sort(self, old: OldTask, done: bool, turn: Turn) -> Reply:
        """Mark an old thing to do as done or not, unless its note was marked meanwhile, and ask about the next."""
        note = self.memory.index.at(old.card)
        if note and note.task is TaskState.UNKNOWN:
            self.memory.edit_card(
                old.card,
                lambda card: card.finished(None) if done else card.still_to_do(),
                signed(f"{'done' if done else 'to do'}: {old.title}", turn.device),
            )
        return self._next_old_task(turn.session, turn.say("sorted_done" if done else "sorted_to_do"))

    @staticmethod
    def _next_old_task(session: Session, said: str) -> Reply:
        """What came of the last old thing to do, then the next one."""
        if not session.questions:
            said = f"{said} {session.say('all_sorted')}"
        return session.reply(said, session.focus)
