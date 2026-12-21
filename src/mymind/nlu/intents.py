"""What the user wants: the output of parsing (design §8). Plain values, no I/O."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Remember:
    """Save a new memory. Everything but `text` is a suggestion the model may fill in."""

    text: str
    title: str | None = None
    type: str | None = None
    when: str | None = None  # the time phrase as spoken ("the other day"); resolved in code
    people: tuple[str, ...] = ()
    places: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    link_to_focus: bool = False  # "that reminds me…": offer to link it to the card just talked about
    link_reason: str | None = None


@dataclass(frozen=True)
class Recall:
    """A question about something remembered. Names are matched against the vault later, in code."""

    question: str
    when: str | None = None  # the time phrase as spoken; resolved in code to a window of days


@dataclass(frozen=True)
class Confirm:
    yes: bool


@dataclass(frozen=True)
class Open:
    """Open a card or a person's, place's or project's page, by name or by what it is about."""

    target: str


@dataclass(frozen=True)
class Follow:
    """Go to one of the links on the card that is open."""

    target: str


@dataclass(frozen=True)
class Back:
    """Go back to the card before."""


@dataclass(frozen=True)
class Link:
    """Link the open card to another one, with a reason if one was given."""

    target: str
    reason: str | None = None


@dataclass(frozen=True)
class Undo:
    """Take back this device's latest change."""


@dataclass(frozen=True)
class Rename:
    """Give the card just talked about a new title ("no, call it…")."""

    title: str


@dataclass(frozen=True)
class Fix:
    """A word on the card just talked about was wrong ("that was Andy, not Annabel")."""

    wrong: str
    right: str


@dataclass(frozen=True)
class AddPage:
    """Make a page ("add a person named…", "create a page for…"). `kind`: person, place, project or topic; None
    until the model (or, without one, "topic") decides."""

    name: str
    kind: str | None = None
    me: bool = False  # "…, that's me": the page is yours


@dataclass(frozen=True)
class IAm:
    """ "My name is…", "call me…": the person page that is you."""

    name: str


@dataclass(frozen=True)
class Wrong:
    """ "That's wrong": take back what was just saved."""


@dataclass(frozen=True)
class StartInterview:
    """ "Ask me something": start asking questions to fill gaps in the vault."""


@dataclass(frozen=True)
class Skip:
    """ "Skip" or "next": another interview question. While a yes-or-no question waits, it means no."""


@dataclass(frozen=True)
class StopInterview:
    """ "Stop", "that's enough", "not now": end the interview."""


@dataclass(frozen=True)
class InterviewAnswer:
    """What was said answers the interview's open question; `memory` is it read as a memory to keep."""

    memory: Remember


@dataclass(frozen=True)
class NotAnAnswer:
    """ "That wasn't an answer": file what was taken for the interview's answer as an ordinary note."""


@dataclass(frozen=True)
class Delete:
    """Delete a card or page: the one being talked about (no target), or the one named. Always asked about first."""

    target: str | None


@dataclass(frozen=True)
class Guessed:
    """The model read a change into words no phrase knows: it is made only after a yes (design §8.1)."""

    intent: Undo | Wrong | Rename | Fix


@dataclass(frozen=True)
class Unknown:
    text: str


Intent = (
    Remember
    | Recall
    | Confirm
    | Open
    | Follow
    | Back
    | Link
    | Undo
    | Rename
    | Fix
    | AddPage
    | IAm
    | Wrong
    | StartInterview
    | Skip
    | StopInterview
    | InterviewAnswer
    | NotAnAnswer
    | Delete
    | Guessed
    | Unknown
)
