"""Undo: which history entry to take back, and what it was, for saying so.

Every change MyMind makes is one history entry, signed with the device it was made from ("link: Lunch -> Alice
[laptop]"), so "undo" said on a device takes back that device's latest change.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum

from .history import UNDO_PREFIX, Commit, History
from .markdown import parse_card

LOOKBACK = 200  # commits searched for a device's latest change


def signed(message: str, device: str | None) -> str:
    return f"{message} [{device}]" if device else message


@dataclass(frozen=True)
class Change:
    """A change `undo` takes back: its kind ("link"), what it was made to, and when."""

    kind: str
    of: str  # a title or a name
    to: str  # for a link, a rename or a corrected name: the other one; else ""
    at: datetime


class Refusal(StrEnum):
    """Why nothing was undone."""

    OFF = "undo_off"  # there's no version history
    NOTHING = "undo_nothing"
    CHANGED_SINCE = "undo_changed_since"


class UndoError(Exception):
    def __init__(self, why: Refusal):
        super().__init__(why.value)
        self.why = why


_KINDS = {
    "remember": r"remember: (?P<of>.+)",
    "page": r"add (?:person|place|project|topic): (?P<of>.+)",
    "add": r"add: (?P<of>.+)",
    "edit": r"(?:edit|resummarize): (?P<of>.+)",
    "rename": r"rename: (?P<of>.+?\.md) to (?P<to>.+)",
    "restore": r"restore: (?P<of>.+) to [0-9a-f]+",
    "delete": r"delete: (?P<of>.+)",
    "done": r"done: (?P<of>.+)",
    "to_do": r"to do: (?P<of>.+)",
    "answer": r"answer about (?P<of>.+)",
    "correct": r"correct name: (?P<of>.+) -> (?P<to>.+)",
    "link": r"link: (?P<of>.+) -> (?P<to>.+)",
    "me": r"me: (?P<of>.+)",
    "quiet": r"keep quiet: (?P<of>.+)",
    "bring_up": r"bring up again: (?P<of>.+)",
    "merge": r"merge \d+ interview answer.*",
}
OTHER = "other"
KINDS = (*_KINDS, OTHER)


def _described(message: str) -> tuple[str, str, str]:
    """The kind of change a history entry records, what it was made to, and the other one if there are two."""
    for kind, form in _KINDS.items():
        if m := re.fullmatch(form, message):
            named = m.groupdict()
            return kind, named.get("of", ""), named.get("to", "")
    return OTHER, "", ""


class Undo:
    """Reads the history; `MemoryService.undo` makes the change."""

    def __init__(self, history: History):
        self.history = history

    def latest(self, device: str) -> tuple[Commit, Change] | None:
        """`device`'s latest change that hasn't been undone (an undo's entry names the one it undid)."""
        undone: set[str] = set()
        for commit in self.history.log(limit=LOOKBACK):
            if commit.message.startswith(UNDO_PREFIX):
                undone.add(commit.message[len(UNDO_PREFIX) :].split(":", 1)[0])
            elif commit.message.endswith(signed("", device)) and commit.sha[:8] not in undone:
                return commit, self._change(commit, device)
        return None

    def before(self, commit: Commit, now: Callable[[str], str | None]) -> dict[str, str | None]:
        """What each note `commit` changed said before it (None: it wasn't there). Raises UndoError if one was changed
        since (`now`: what it says now), as that change would be lost."""
        if any(now(path) != self.history.read(commit.sha, path) for path in commit.paths):
            raise UndoError(Refusal.CHANGED_SINCE)
        return {path: self.history.before(commit.sha, path) for path in commit.paths}

    def _change(self, commit: Commit, device: str) -> Change:
        kind, of, to = _described(commit.message.removesuffix(signed("", device)))
        was, now = self.history.before, self.history.read
        at = datetime.fromtimestamp(commit.time, UTC)
        return Change(kind, self._title(of, commit, was, now), self._title(to, commit, now, was), at)

    @staticmethod
    def _title(name: str, commit: Commit, *versions: Callable[[str, str], str | None]) -> str:
        """The title of the note, where the entry names its file."""
        if name not in commit.paths:
            return name
        texts = (version(commit.sha, name) for version in versions)
        return next((parse_card(text, fallback_title=name).title for text in texts if text is not None), name)
