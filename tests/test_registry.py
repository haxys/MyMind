"""The model chooses from every intent MyMind has, each declared once (design §8.1)."""

import pytest

from conftest import FakeLlm
from mymind.nlu.intents import (
    AddPage,
    Back,
    Fix,
    Follow,
    Guessed,
    IAm,
    Link,
    NotAnAnswer,
    Open,
    Recall,
    Rename,
    Skip,
    StartInterview,
    StopInterview,
    Undo,
    Unknown,
    Wrong,
)
from mymind.nlu.parser import Parser
from mymind.testdata.seed import FRIEND, NEIGHBOR

# Said in words no rule knows, so only the model can tell what they mean.
ODD = "Lisbon, the trip with Bob"


@pytest.mark.parametrize(
    ("answer", "intent"),
    [
        ({"intent": "open", "target": "Lisbon"}, Open("Lisbon")),
        ({"intent": "follow", "target": "Lisbon"}, Follow("Lisbon")),
        ({"intent": "back"}, Back()),
        ({"intent": "add_page", "name": "Lisbon", "kind": "place"}, AddPage("Lisbon", "place")),
        ({"intent": "i_am", "name": "Bob"}, IAm("Bob")),
        ({"intent": "start_interview"}, StartInterview()),
    ],
)
def test_the_model_can_choose_any_command(answer, intent):
    assert Parser(FakeLlm(answer)).parse(ODD) == intent


def test_a_name_the_model_invents_is_not_kept():
    assert Parser(FakeLlm({"intent": "i_am", "name": "Charlie"})).parse(ODD) == Unknown(ODD)


def test_a_page_the_model_cannot_place_is_a_topic():
    assert Parser(FakeLlm({"intent": "add_page", "name": "Lisbon", "kind": "planet"})).parse(ODD) == AddPage(
        "Lisbon", "topic"
    )


def test_open_without_a_target_opens_what_was_said():
    assert Parser(FakeLlm({"intent": "open", "target": None})).parse(ODD) == Open(ODD)


@pytest.mark.parametrize(
    ("answer", "change"),
    [
        ({"intent": "undo"}, Undo()),
        ({"intent": "rename", "new_title": "Lisbon"}, Rename("Lisbon")),
        ({"intent": "fix", "wrong": "Lisbon", "right": "Bob"}, Fix("Lisbon", "Bob")),
        ({"intent": "wrong"}, Wrong()),
    ],
)
def test_a_change_on_the_models_word_is_a_guess_to_confirm(answer, change):
    assert Parser(FakeLlm(answer)).parse(ODD) == Guessed(change)


def test_a_link_on_the_models_word_is_a_link_which_is_always_confirmed():
    assert Parser(FakeLlm({"intent": "link", "target": "Lisbon"})).parse(ODD) == Link("Lisbon")


def test_interview_commands_are_offered_only_during_an_interview():
    llm = FakeLlm({"intent": "recall"})
    Parser(llm).parse(ODD)
    assert not {"skip", "stop_interview", "not_an_answer"} & set(llm.offered)
    assert "start_interview" in llm.offered


@pytest.mark.parametrize(
    ("answer", "intent"),
    [
        ({"intent": "skip"}, Skip()),
        ({"intent": "stop_interview"}, StopInterview()),
        ({"intent": "not_an_answer"}, NotAnAnswer()),
    ],
)
def test_during_an_interview_the_model_can_skip_or_stop(answer, intent):
    llm = FakeLlm(answer, answers=False)
    assert Parser(llm).parse(ODD, answering=f"How did you meet {FRIEND}?") == intent
    assert "start_interview" not in llm.offered


def test_an_intent_not_on_offer_is_unknown():
    assert Parser(FakeLlm({"intent": "skip"})).parse(ODD) == Unknown(ODD)


def test_yes_and_no_are_offered_only_while_a_question_waits():
    llm = FakeLlm({"intent": "recall"})
    Parser(llm).parse(f"{NEIGHBOR}, the trip with Bob")
    assert not {"agree", "decline"} & set(llm.offered)
    Parser(llm).parse(f"{NEIGHBOR}, the trip with Bob", confirming=True)
    assert {"agree", "decline"} <= set(llm.offered)


def test_every_command_is_on_offer_outside_an_interview():
    llm = FakeLlm({"intent": "recall"})
    assert Parser(llm).parse(ODD) == Recall(ODD)
    assert set(llm.offered) == {
        "remember", "recall", "open", "follow", "back", "link", "delete", "undo", "rename", "fix", "wrong", "add_page",
        "i_am", "start_interview", "other",
    }  # fmt: skip
