""" "Don't bring this up": replays and interviews leave a note alone; a question still finds it.

Done at once when it's plain which note is meant, as "undo" takes it back; asked about first otherwise. Keeping a page
quiet keeps the notes about that person or place quiet too.
"""

from __future__ import annotations

from datetime import timedelta

from .answering import Reply
from .core.card import EntityKind
from .core.index import NoteRow
from .core.service import MemoryService
from .dialogue import KeepNoteQuiet, Session, Turn
from .interviewing import Interviewer
from .navigate import Navigator, bare_name
from .nlu.names import Match, NameResolver
from .phrasing import sentence_end


class Quieter:
    def __init__(self, memory: MemoryService, navigator: Navigator, interviewer: Interviewer, fresh: timedelta):
        """`fresh`: for how long after something was said "this" still means the note it was about."""
        self.memory = memory
        self.navigator = navigator
        self.interviewer = interviewer
        self.fresh = fresh

    def keep(self, target: str | None, turn: Turn, *, sure: bool) -> Reply:
        """`sure`: it was plainly asked for, not the model's guess."""
        session = turn.session
        if target is None:
            if session.interview:
                return self._leave_subject(turn)
            note = self._just_talked_about(turn)
            if note is None:
                return Reply(session.say("quiet_which"))
            sure = sure or session.replay is not None
        else:
            note = self.navigator.named(target) or self._page_of(target, turn.device)
            if note is None:
                note, sure = self.navigator.find(target, turn.when), False
            if note is None:
                return Reply(session.say("not_found", target=sentence_end(target)))
        if not sure:
            session.questions.append(KeepNoteQuiet(note.path, note.title))
            return session.reply("", note.path)
        return Reply(self.quieten(note.path, session, turn.device), note.path)

    def quieten(self, rel: str, session: Session, device: str) -> str:
        """Mark the note, and say so."""
        note = self.memory.index.at(rel)
        if note is None:
            return session.say("quiet_which")
        self.memory.bring_up(rel, False, device)
        session.added = True  # "that's not right" takes it back
        return session.say("quieted_page" if note.is_page else "quieted", title=note.title)

    def _just_talked_about(self, turn: Turn) -> NoteRow | None:
        focus = turn.session.focus
        if focus is None or turn.before is None or turn.when - turn.before > self.fresh:
            return None
        return self.memory.index.at(focus)

    def _leave_subject(self, turn: Turn) -> Reply:
        """During an interview, "this" is what it's asking about: it's left alone, and the next question comes."""
        session = turn.session
        if session.interview is None:
            return Reply(session.say("quiet_which"))
        asked = session.interview.question
        note = self.interviewer.asked_about(asked)
        if note is None and asked.kind in (EntityKind.PERSON, EntityKind.PLACE):
            note = self.memory.index.at(self.memory.add_entity(EntityKind(asked.kind), asked.about, turn.device))
        said = self.quieten(note.path, session, turn.device) if note else ""
        return Reply(f"{said} {self.interviewer.leave_subject(session)}".strip(), note.path if note else None)

    def _page_of(self, target: str, device: str) -> NoteRow | None:
        """The page of someone or somewhere the notes know by this name, made if there's none: it holds the mark."""
        known = NameResolver(self.memory.index).resolve(bare_name(target), EntityKind.PERSON)
        if known.status != Match.KNOWN:
            return None
        if not known.has_page:
            return self.memory.index.at(self.memory.add_entity(known.kind, known.name, device))
        return next((n for n in self.memory.index.resolve(known.name) if n.is_page), None)
