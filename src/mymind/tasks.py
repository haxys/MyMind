"""What you have said you'd do: what is still open, how it's read out, and which of it you just said you did."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

from .core.card import TASK, TaskState
from .core.index import Index, NoteRow, SearchFilters
from .nlu.finished import which_is_done
from .nlu.llm import LlmClient
from .phrasing import mid_sentence
from .saying import Replies

AT_ONCE = 3  # read out before asking whether to go on
LIKELY = 5  # open tasks, those that share most with what was said, that the model is asked about
ALL = -1


class Tasks:
    def __init__(self, index: Index):
        self.index = index

    def still_open(self, people: tuple[str, ...] = ()) -> list[NoteRow]:
        """The open ones (about any of `people`, if given), the soonest due first; those with no date last."""
        found = self._in_state(TaskState.OPEN, people)
        return sorted(found, key=lambda n: (n.due is None, n.due or "", n.created or ""))

    def unknown(self) -> list[NoteRow]:
        """Those that don't say whether they were done, the newest first."""
        return sorted(self._in_state(TaskState.UNKNOWN), key=lambda n: n.created or "", reverse=True)

    def done_by(self, said: str, llm: LlmClient) -> NoteRow | None:
        """The open task that `said` says was done, if any. The model is only asked when one shares a word with it."""
        alike = [r.note for r in self.index.find(said, SearchFilters(type=TASK), ALL)]
        likely = [n for n in alike if n.task == TaskState.OPEN][:LIKELY]
        if not likely:
            return None
        found = which_is_done(llm, said, [n.title for n in likely])
        return None if found is None else likely[found]

    def _in_state(self, state: TaskState, people: tuple[str, ...] = ()) -> list[NoteRow]:
        found = self.index.find("", SearchFilters(type=TASK, people=people), ALL)
        return [r.note for r in found if r.note.task == state]


def task_said(task: NoteRow, today: date, say: Replies) -> str:
    """ "Return the drill, due January 8th." """
    title = task.title.rstrip(".")
    if not task.due:
        return say("task_undated", task=title)
    due = date.fromisoformat(task.due)
    return say(
        "task_overdue" if due < today else "task_due", task=title, date=mid_sentence(say.date(due, today), due, today)
    )


def old_task_asked(task: NoteRow, today: date, say: Replies) -> str:
    """ "From May 10th: Clear the gutter. Is that done?" """
    written = say.date(date.fromisoformat(task.day), today) if task.day else ""
    return say("ask_old_task", date=written, task=task.title.rstrip("."))


def tasks_said(tasks: Sequence[NoteRow], today: date, say: Replies) -> str:
    return " ".join(task_said(t, today, say) for t in tasks)
