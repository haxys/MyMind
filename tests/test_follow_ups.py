"""A question that only makes sense after the one before: "And who was with me?" (design §9)."""

from datetime import datetime, timedelta, timezone

import pytest

from conftest import FakeLlm
from mymind.assistant import Assistant
from mymind.core.card import CardDraft
from mymind.nlu.parser import Parser

ASKED = datetime(2026, 12, 19, 10, 0, tzinfo=timezone(timedelta(hours=-5)))
LATER = ASKED + timedelta(seconds=40)
FIRST = "When did I climb at the quarry?"
NEXT = "And who was with me?"
IN_FULL = {"follows": True, "question": "Who was with me when I climbed at the quarry?"}


@pytest.fixture
def climbs(empty_memory):
    def note(title, text, day):
        empty_memory.remember(CardDraft(title=title, summary=text, raw=text, type="event", occurred=day))

    note("Climbing", "Climbed at the quarry. Zanele belayed.", "2026-10-02")
    note("Chess", "Played chess at the library.", "2026-10-05")
    return empty_memory


def talk(memory, follow=IN_FULL, **reply):
    llm = FakeLlm(reply={"found": True, "answer": "In the autumn.", "sources": [1], **reply}, follow=follow)
    return Assistant(memory, Parser(llm)), llm


def ask(assistant, question, at=LATER, device="air"):
    return assistant.handle(question, device=device, spoken_at=at)


def was_read(llm, title):
    """Whether the last question was answered from the note called `title`."""
    return "Notes:" in llm.asked[-1] and f"title: {title}\n" in llm.asked[-1]


def test_a_question_that_leans_on_the_last_one_is_answered_about_the_same_thing(climbs):
    a, llm = talk(climbs)
    ask(a, FIRST, ASKED)
    reply = ask(a, NEXT)
    assert IN_FULL["question"] in llm.asked[-1]
    assert [m.title for m in reply.matches] == ["Climbing"]


def test_the_notes_behind_the_last_answer_are_read_again_even_if_the_search_misses_them(climbs):
    a, llm = talk(climbs, follow={"follows": True, "question": "Who belonged to the chess club?"})
    ask(a, FIRST, ASKED)
    ask(a, NEXT)
    assert was_read(llm, "Climbing")


def test_one_follow_up_can_lead_to_another(climbs):
    a, llm = talk(climbs)
    ask(a, FIRST, ASKED)
    ask(a, NEXT)
    ask(a, "What about her?", LATER + timedelta(seconds=40))
    in_between = next(asked for asked in reversed(llm.asked) if "Notes:" not in asked)
    assert IN_FULL["question"] in in_between  # it's told what the last question meant, not only its words


def test_a_question_that_stands_by_itself_is_asked_as_it_was_said(climbs):
    a, llm = talk(climbs, follow={"follows": False, "question": "Did I climb at the library?"})
    ask(a, FIRST, ASKED)
    ask(a, "Where did I play chess?")
    assert "Where did I play chess?" in llm.asked[-1]
    assert was_read(llm, "Chess")
    assert not was_read(llm, "Climbing")


def forgotten(assistant, llm, at=LATER, device="air"):
    before = len(llm.asked)
    ask(assistant, NEXT, at, device)
    return not any(FIRST in asked for asked in llm.asked[before:])


def test_after_a_minute_the_last_question_is_forgotten(climbs):
    a, llm = talk(climbs)
    ask(a, FIRST, ASKED)
    assert forgotten(a, llm, at=ASKED + timedelta(seconds=61))


def test_a_question_asked_on_another_device_is_not_followed_up(climbs):
    a, llm = talk(climbs)
    ask(a, FIRST, ASKED)
    assert forgotten(a, llm, device="desk")


def test_saying_anything_but_a_question_ends_the_follow_ups(climbs):
    a, llm = talk(climbs)
    ask(a, FIRST, ASKED)
    ask(a, "Undo.", ASKED + timedelta(seconds=10))
    assert forgotten(a, llm)


@pytest.mark.parametrize("follow", [{"follows": True, "question": ""}, {"follows": True}, {"follows": "?"}])
def test_if_the_model_cant_say_what_it_means_the_question_is_asked_as_it_was_said(climbs, follow):
    a, llm = talk(climbs, follow=follow)
    ask(a, FIRST, ASKED)
    ask(a, "Where did I play chess?")
    assert "Where did I play chess?" in llm.asked[-1]


def test_a_note_deleted_since_is_not_read_again(climbs):
    a, llm = talk(climbs, follow={"follows": True, "question": "Who belonged to the chess club?"})
    climbing = ask(a, FIRST, ASKED).card
    climbs.delete(climbing, "delete")
    ask(a, NEXT)
    assert not was_read(llm, "Climbing")


def test_nothing_about_a_follow_up_is_saved(climbs):
    def saved():
        return {p: p.read_text() for p in climbs.vault.root.rglob("*.md")}

    a, _ = talk(climbs)
    before = saved()
    ask(a, FIRST, ASKED)
    ask(a, NEXT)
    assert saved() == before


def test_a_time_in_a_follow_up_still_narrows_the_search(climbs):
    text = "Climbed at the quarry in the rain."
    climbs.remember(CardDraft(title="Wet climb", summary=text, raw=text, type="event", occurred="2026-11-20"))
    a, _ = talk(climbs, follow={"follows": True, "question": "Did I climb at the quarry in November?"}, sources=[])
    ask(a, "Where did I play chess?", ASKED)
    found = [m.title for m in ask(a, "What about in November?").matches]
    assert "Wet climb" in found
    assert "Climbing" not in found


def test_without_a_model_the_question_is_asked_as_it_was_said(climbs):
    a = Assistant(climbs, Parser(None))
    ask(a, FIRST, ASKED)
    assert "chess" in ask(a, "Where did I play chess?").text
