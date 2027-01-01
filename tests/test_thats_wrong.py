""" "That's not right" takes back what was just added, and nothing else: "undo" is for going further back."""

from datetime import datetime

import pytest

from conftest import FakeLlm
from mymind.assistant import Assistant
from mymind.nlu.parser import Parser

KEY = "Remember the spare key is under the blue pot."
WRONG = ["That's not right.", "No, that's wrong.", "Das stimmt nicht."]  # the last one only the model understands


@pytest.fixture
def llm():
    return FakeLlm({"intent": "wrong"}, reply={"found": True, "answer": "Rafael.", "sources": [1]}, answers=False)


@pytest.fixture
def say(memory, llm):
    assistant = Assistant(memory, Parser(llm))

    def said(text):
        return assistant.handle(text, device="air", spoken_at=datetime.now().astimezone())

    return said


@pytest.fixture
def key(memory, say):
    """A note saved earlier, and whether it is still there."""
    rel = say(KEY).card
    say("No.")  # no page for anyone new
    return memory.vault.abs(rel)


@pytest.mark.parametrize("wrong", WRONG)
@pytest.mark.parametrize(
    "before",
    [
        "Who made paella?",
        "Delete the note about paella.",  # asked about, and not done
        "Ask me something.",
    ],
)
def test_it_leaves_earlier_notes_alone_if_nothing_was_added_since(key, say, before, wrong):
    say(before)
    for _ in range(2):  # saying it again doesn't either
        assert not say(wrong).text.startswith("Undo")
        assert key.exists()


def test_it_says_how_to_go_further_back(key, say):
    say("Who made paella?")
    assert say("That's not right.").text.endswith('say "undo".')


def test_no_to_a_page_still_leaves_the_note_to_take_back(memory, say, llm):
    llm.answer = {"people": ["Zanele"]}
    saved = say("Remember I had coffee with Zanele.")
    assert saved.asks
    say("No.")
    assert say("That's wrong.").text.startswith("Undone")
    assert not memory.vault.abs(saved.card).exists()


def test_a_wrong_answer_after_something_misheard_still_removes_nothing(key, say, llm):
    say("Who made paella?")
    llm.answer = {"intent": "other"}
    say("Um, wait.")
    say("That's wrong.")
    assert key.exists()


def test_after_an_undo_it_doesnt_take_back_one_more(key, say):
    say("Remember the gate code is 1234.")
    say("Undo.")
    say("That's wrong.")
    assert key.exists()


@pytest.mark.parametrize("wrong", WRONG[:2])
def test_right_after_saving_it_takes_the_note_back(memory, say, wrong):
    rel = say(KEY).card
    assert say(wrong).text.startswith("Undone")
    assert not memory.vault.abs(rel).exists()


def test_in_words_only_the_model_knows_it_asks_before_taking_the_note_back(memory, say):
    rel = say(KEY).card
    assert say(WRONG[2]).asks
    assert memory.vault.abs(rel).exists()
    say("yes")
    assert not memory.vault.abs(rel).exists()


def test_undo_still_takes_back_the_last_note_after_a_question(key, say):
    say("Who made paella?")
    assert say("Undo.").text.startswith("Undone")
    assert not key.exists()
