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
    events: tuple[str, ...] = ()  # named ones: "Burning Man", not "dinner"
    tags: tuple[str, ...] = ()
    link_to_focus: bool = False  # "that reminds me…": offer to link it to the card just talked about
    link_reason: str | None = None
    about_me: bool = False  # it says something about the speaker: linked to their About Me page (design §8.2)


@dataclass(frozen=True)
class Recall:
    """A question about something remembered. Names are matched against the vault later, in code."""

    question: str
    when: str | None = None  # the time phrase as spoken; resolved in code to a window of days


@dataclass(frozen=True)
class Confirm:
    yes: bool


@dataclass(frozen=True)
class Undo:
    """Take back this device's latest change ("undo"), however long ago it was."""


@dataclass(frozen=True)
class Wrong:
    """ "That's not right", "that wasn't an answer": take back what was just added, if anything was."""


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
class Delete:
    """Delete the card or page named (None: no name was given). Always asked about first."""

    target: str | None


@dataclass(frozen=True)
class KeepQuiet:
    """ "Don't bring this up": replays and interviews leave a note alone. `target`: the one named; None: the one just
    talked about."""

    target: str | None


@dataclass(frozen=True)
class Replay:
    """ "Take me back to Lisbon": notes read out in the words they were said in, oldest first."""

    subject: str | None  # who, where, when or what; None: what was just asked about
    thought: str | None = None  # "think of": what you thought of it then is wanted, rather than all there is


@dataclass(frozen=True)
class Guessed:
    """The model read a change into words no phrase knows: it is made only after a yes (design §8.1)."""

    intent: Undo | Wrong | KeepQuiet


@dataclass(frozen=True)
class Unknown:
    text: str


Intent = (
    Remember
    | Recall
    | Confirm
    | Undo
    | Wrong
    | StartInterview
    | Skip
    | StopInterview
    | InterviewAnswer
    | Delete
    | KeepQuiet
    | Replay
    | Guessed
    | Unknown
)
