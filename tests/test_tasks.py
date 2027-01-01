"""Promises and other things to do: open until done, read out soonest first, closed when you say you did them."""

from datetime import datetime, timedelta, timezone

import pytest

from conftest import FakeLlm
from mymind.assistant import Assistant
from mymind.core.card import CardDraft
from mymind.core.index import SearchFilters
from mymind.core.markdown import parse_card
from mymind.core.service import MemoryService
from mymind.nlu.parser import Parser

NOW = datetime(2026, 12, 19, 10, 0, tzinfo=timezone(timedelta(hours=-5)))  # a Saturday
ASK = "What have I said I'd do?"
TASKS = {"asks": "open_tasks", "event": "", "when": None}


@pytest.fixture
def notes(tmp_path):
    """An empty vault that keeps its history, so that changes can be undone."""
    m = MemoryService(tmp_path / "vault", tmp_path / "s", commit_quiet_s=60)
    yield m
    m.close()


def to_do(memory, title, due=None, people=(), **draft):
    made = CardDraft(title=title, summary=f"{title}.", type="task", due=due, people=list(people), **draft)
    return memory.remember(made, NOW - timedelta(days=9))[1]


def old_task(memory, title, day="2026-05-10"):
    """A task from before notes said whether they were done."""
    text = f"---\ntype: task\ncreated: {day}\noccurred: {day}\n---\n# {title}\n\n{title}.\n"
    memory.write_note(f"cards/{title}.md", text, f"add: {title}")


def header(memory, rel):
    return parse_card(memory.vault.read(rel)).meta


def talk(memory, **llm):
    return Assistant(memory, Parser(FakeLlm(**llm)))


def say(assistant, text, at=NOW):
    return assistant.handle(text, device="air", spoken_at=at)


def saved_as(memory, said, when=None, *, llm=True, type="task"):
    """The header of the note that saying `said` makes."""
    answer = {"intent": "remember", "type": type, "title": "It", "when": when}
    a = talk(memory, answer=answer) if llm else Assistant(memory, Parser(None))
    return header(memory, say(a, said).card)


# ---------------------------------------------------------------- the note's header
def test_a_promise_is_saved_as_open_with_who_it_is_for_and_when_it_is_due(notes):
    answer = {
        "intent": "remember",
        "type": "task",
        "title": "Lend Theo the tent",
        "when": "on Friday",
        "people": ["Theo"],
    }
    rel = say(talk(notes, answer=answer), "I told Theo I'd lend him the tent on Friday.").card
    text = notes.vault.read(rel)
    assert "\ndone:\n" in text  # an empty date, to fill in by hand in Obsidian
    assert str(header(notes, rel)["due"]) == "2026-12-25"
    assert header(notes, rel)["people"] == ["[[Theo]]"]


def test_a_note_that_is_no_task_says_nothing_of_being_done(notes):
    assert not {"due", "done"} & set(saved_as(notes, "I fed the cat.", type="event"))


@pytest.mark.parametrize("when", [None, "yesterday"])  # the day it was promised isn't the day it's due
def test_a_task_with_no_day_ahead_has_no_due_date(notes, when):
    assert "due" not in saved_as(notes, "I told Theo yesterday I'd lend him the tent.", when)


@pytest.mark.parametrize(
    ("when", "due"),
    [
        ("by Friday", "2026-12-25"),
        ("by January 8th", "2027-01-08"),
        ("the 27th", "2026-12-27"),
        ("by the 4th", "2027-01-04"),
        ("today", "2026-12-19"),
    ],
)
def test_a_due_date_is_the_next_such_day(notes, when, due):
    assert str(saved_as(notes, f"I have to return the drill {when}.", when)["due"]) == due


def test_remember_to_makes_a_task_even_without_a_model(notes):
    meta = saved_as(notes, "Remember to call the dentist tomorrow.", llm=False)
    assert meta["type"] == "task"
    assert str(meta["due"]) == "2026-12-20"


# ---------------------------------------------------------------- what is still to do
@pytest.fixture
def asked(notes):
    return talk(notes, asked=TASKS)


def test_open_tasks_are_read_out_soonest_first_then_those_with_no_date(notes, asked):
    to_do(notes, "Write a reference")
    to_do(notes, "Return the drill", "2027-01-08")
    to_do(notes, "Lend Theo the tent", "2026-12-16")
    assert say(asked, ASK).text == (
        "I have 3 things still to do: Lend Theo the tent, which was due Wednesday the 16th."
        " Return the drill, due January 8th, 2027. Write a reference."
    )


@pytest.mark.parametrize("done", ["2026-12-10", "true", "yes"])
def test_what_is_done_is_not_read_out(notes, asked, done):
    to_do(notes, "Return the drill")
    path = notes.vault.abs(to_do(notes, "Lend Theo the tent"))
    path.write_text(path.read_text(encoding="utf-8").replace("done:", f"done: {done}"), encoding="utf-8")
    notes.on_file_changed(path)
    assert say(asked, ASK).text == "I have 1 thing still to do: Return the drill."


def test_a_few_are_read_at_a_time(notes, asked):
    for day in range(1, 9):
        to_do(notes, f"Job {day}", f"2027-01-0{day}")
    first = say(asked, ASK)
    assert first.asks
    assert "Job 3" in first.text
    assert "Job 4" not in first.text
    assert first.text.endswith("There are 5 more. Shall I go on?")
    second = say(asked, "yes").text
    assert second.startswith("Job 4, due January 4th, 2027.")
    assert second.endswith("There are 2 more. Shall I go on?")
    assert say(asked, "no").text == "OK."


def test_going_on_changes_nothing_that_thats_wrong_could_take_back(notes, asked):
    for n in range(5):
        to_do(notes, f"Job {n}", device="air")
    say(asked, ASK)
    say(asked, "yes")
    say(asked, "That's wrong.")
    assert len(notes.find("Job", limit=9)) == 5


def test_a_question_asked_once_over_gets_them_all(notes, asked):
    for n in range(5):
        to_do(notes, f"Job {n}")
    text = asked.answer(ASK, NOW).text  # `mymind ask`: there's nobody to say yes
    assert all(f"Job {n}" in text for n in range(5))
    assert "Shall I" not in text


def test_asked_about_someone_only_what_concerns_them_is_read(notes, asked):
    to_do(notes, "Lend Theo the tent", people=["Theo"])
    to_do(notes, "Send Elena the photos", people=["Elena"])
    assert say(asked, "What do I still have to do for Elena?").text.endswith("to do: Send Elena the photos.")


def test_old_tasks_are_never_read_out_as_open(notes, asked):
    old_task(notes, "Clear the gutter")
    unknown = "1 older note doesn't say whether it was done."
    assert asked.answer(ASK, NOW).text == f"I know of nothing that is still to do. {unknown}"
    to_do(notes, "Return the drill")
    assert asked.answer(ASK, NOW).text == f"I have 1 thing still to do: Return the drill. {unknown}"


def test_other_words_for_it_are_understood_and_any_other_question_is_answered_as_usual(notes):
    to_do(notes, "Return the drill")
    for said in ("What do I still have to do?", "Tell me my open tasks.", "Do I have any to-dos left?"):
        assert "1 thing still to do" in say(talk(notes, asked=TASKS), said).text
    a = talk(notes, reply={"found": True, "answer": "In the shed.", "sources": [1]})
    assert "still to do" not in say(a, "What have I said I'd do with the drill?").text


# ---------------------------------------------------------------- going through the old ones
@pytest.fixture
def sorting(notes, asked):
    """Three old tasks, with the first being asked about."""
    for day, title in (("08", "Paint the shed"), ("10", "Clear the gutter"), ("09", "Fix the gate")):
        old_task(notes, title, f"2026-05-{day}")
    offer = say(asked, ASK)
    assert offer.text.endswith("3 older notes don't say whether they were done. Shall I ask you about them?")
    assert offer.asks
    first = say(asked, "yes").text
    assert first.endswith("From May 10th: Clear the gutter. Is that done?")
    return asked


def done_of(memory, title):
    """What its header says of being done; "unsaid" if nothing."""
    return header(memory, f"cards/{title}.md").get("done", "unsaid")


def test_going_through_the_old_tasks_marks_each_as_you_answer(notes, sorting):
    assert say(sorting, "yes").text == "Done. From May 9th: Fix the gate. Is that done?"
    assert say(sorting, "no").text == "Still to do. From May 8th: Paint the shed. Is that done?"
    assert say(sorting, "skip").text == "OK. That's all of them."
    assert done_of(notes, "Clear the gutter") is True  # nobody said which day
    assert done_of(notes, "Fix the gate") is None
    assert done_of(notes, "Paint the shed") == "unsaid"
    assert "to do: Fix the gate." in say(sorting, ASK).text


def test_stopping_halfway_leaves_the_rest_as_they_were(notes, sorting):
    say(sorting, "yes")
    assert not say(sorting, "stop").asks
    assert say(sorting, "yes").text == "There's nothing to confirm."
    assert done_of(notes, "Fix the gate") == "unsaid"


@pytest.mark.parametrize(("answer", "mark"), [("yes", "done"), ("no", "still to do")])
def test_a_mark_can_be_undone(notes, sorting, answer, mark):
    say(sorting, answer)
    assert say(sorting, "undo").text == f"Undone: marking Clear the gutter as {mark}."
    assert done_of(notes, "Clear the gutter") == "unsaid"


def test_a_task_marked_by_hand_meanwhile_keeps_that_mark(notes, sorting):
    rel = "cards/Clear the gutter.md"
    notes.edit_card(rel, lambda c: c.finished("2026-05-24"), "edit")
    say(sorting, "no")
    assert str(done_of(notes, "Clear the gutter")) == "2026-05-24"


def test_a_no_to_going_through_them_changes_nothing(notes, asked):
    old_task(notes, "Clear the gutter")
    say(asked, ASK)
    assert say(asked, "no").text == "OK."
    assert done_of(notes, "Clear the gutter") == "unsaid"


def test_the_old_ones_are_offered_after_the_open_ones_are_all_read(notes, asked):
    old_task(notes, "Clear the gutter")
    for n in range(4):
        to_do(notes, f"Job {n}")
    assert say(asked, ASK).text.endswith("Shall I go on?")
    assert say(asked, "yes").text.endswith("Shall I ask you about it?")


def test_the_model_is_told_whether_a_task_was_done(notes):
    to_do(notes, "Return the drill", "2027-01-08")
    old_task(notes, "Clear the gutter")
    llm = FakeLlm(reply={"found": False, "answer": "", "sources": []})
    a = Assistant(notes, Parser(llm))
    say(a, "Where is the drill?")
    assert "not done yet; due: January 8th" in llm.asked[-1]
    say(a, "Where is the gutter?")
    assert "not known whether it was done" in llm.asked[-1]


def test_without_a_model_a_finished_task_is_read_with_the_day_it_was_done(notes):
    rel = to_do(notes, "Return the drill", "2026-12-12")
    notes.edit_card(rel, lambda c: c.finished("2026-12-10"), "done")
    said = say(Assistant(notes, Parser(None)), "Where is the drill?").text
    assert said.endswith("Return the drill. Done December 10th.")


def test_questions_cost_no_extra_model_call_in_a_vault_with_no_tasks(notes):
    notes.remember(CardDraft(title="Drill", summary="The drill is in the shed.", type="fact"))
    llm = FakeLlm(reply={"found": True, "answer": "In the shed.", "sources": [1]})
    say(Assistant(notes, Parser(llm)), "Where is the drill?")
    assert len(llm.asked) == 1


# ---------------------------------------------------------------- closing one by mentioning it
LIGHT = "Fix Mom's porch light"
DID = {"intent": "remember", "type": "event", "title": "Porch light", "when": None}


def mentions(memory, done=1, said="I fixed Mom's porch light.", **answer):
    a = talk(memory, answer={**DID, **answer}, done=done)
    return a, say(a, said)


def test_saying_you_did_it_offers_to_close_the_task_and_undo_opens_it_again(notes):
    rel = to_do(notes, LIGHT)
    a, reply = mentions(notes)
    assert reply.text == f"Saved: Porch light. Is this done now: {LIGHT}?"
    assert reply.asks
    assert say(a, "yes").text == f"Marked as done: {LIGHT}."
    assert str(header(notes, rel)["done"]) == "2026-12-19"
    assert say(a, "undo").text == f"Undone: marking {LIGHT} as done."
    assert header(notes, rel)["done"] is None


def test_it_was_done_the_day_you_say_you_did_it(notes):
    rel = to_do(notes, LIGHT)
    a, _ = mentions(notes, said="I fixed Mom's porch light yesterday.", when="yesterday")
    say(a, "yes")
    assert str(header(notes, rel)["done"]) == "2026-12-18"


def test_a_no_leaves_the_task_open(notes):
    rel = to_do(notes, LIGHT)
    a, _ = mentions(notes)
    assert say(a, "no").text == "OK, it's still to do."
    assert header(notes, rel)["done"] is None


@pytest.mark.parametrize("done", [0, 7, None, "1"])  # none of them, or no usable answer
def test_a_note_that_closes_nothing_asks_nothing(notes, done):
    to_do(notes, LIGHT)
    assert mentions(notes, done)[1].text == "Saved: Porch light."


def test_a_new_task_closes_no_other(notes):
    to_do(notes, LIGHT)
    assert not mentions(notes, type="task", said="I have to fix Mom's porch light again.")[1].asks


def test_an_old_task_is_not_asked_about(notes):
    old_task(notes, LIGHT)
    assert not mentions(notes)[1].asks


# ---------------------------------------------------------------- mentioned when it's relevant
@pytest.fixture
def theo(notes):
    climb = CardDraft(title="Climbing", summary="Climbed at the quarry with Theo.", type="event", people=["Theo"])
    notes.remember(climb, NOW - timedelta(days=20))
    to_do(notes, "Lend Theo the tent", "2026-12-27", people=["Theo"])
    to_do(notes, "Call Theo", people=["Theo"])
    return notes


def climbed(memory, found=True):
    """A model that answers from the climb, the oldest note."""
    return talk(memory, reply={"found": found, "answer": "At the quarry." if found else "", "sources": [1]})


def test_an_answer_about_someone_ends_with_the_soonest_thing_to_do_for_them_once(theo):
    a = climbed(theo)
    asked = "Where did I climb with Theo?"
    assert say(a, asked).text.endswith("I still have this to do: Lend Theo the tent, due December 27th.")
    assert "still have this" not in say(a, asked).text  # said already today


def test_nothing_is_added_to_an_answer_that_names_no_one(theo):
    assert "still have" not in say(climbed(theo), "Where is the quarry?").text


def test_nothing_is_added_when_there_was_no_answer(theo):
    assert "still have" not in say(climbed(theo, found=False), "Where did I climb with Theo?").text


def test_a_question_from_a_terminal_gets_only_its_answer(theo):
    assert "still have" not in climbed(theo).answer("Where did I climb with Theo?", NOW).text


def test_a_task_not_to_be_brought_up_is_only_read_when_you_ask_for_the_open_ones(theo, asked):
    for task in theo.index.find("", SearchFilters(type="task"), -1):
        theo.bring_up(task.note.path, wanted=False)
    assert "tent" not in say(climbed(theo), "When did I climb with Theo?").text
    assert "tent" in say(asked, ASK).text
