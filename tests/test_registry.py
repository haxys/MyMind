"""The model chooses from every intent MyMind has, each declared once (design §8.1)."""

import pytest

from conftest import FakeLlm
from mymind.nlu.intents import (
    AddPage,
    Back,
    Confirm,
    Fix,
    Follow,
    Guessed,
    Link,
    Open,
    Recall,
    Remember,
    Rename,
    Skip,
    StartInterview,
    StopInterview,
    Undo,
    Unknown,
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
        ({"intent": "start_interview"}, StartInterview()),
    ],
)
def test_the_model_can_choose_any_command(answer, intent):
    assert Parser(FakeLlm(answer)).parse(ODD) == intent


def test_a_name_the_model_invents_is_not_kept():
    assert Parser(FakeLlm({"intent": "add_page", "name": "Charlie"})).parse(ODD) == Unknown(ODD)


@pytest.mark.parametrize(("flag", "about_me"), [(True, True), (False, False), ("yes", False), (None, False)])
def test_a_memory_is_about_you_only_when_the_model_says_so_plainly(flag, about_me):
    said = "My name is Bob."
    intent = Parser(FakeLlm({"intent": "remember", "about_me": flag})).parse(said)
    assert intent == Remember(text=said, about_me=about_me)


def test_telling_your_name_is_no_command_of_its_own():
    llm = FakeLlm({"intent": "remember"})
    Parser(llm).parse("Call me Bob.")
    assert "i_am" not in llm.offered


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
    ],
)
def test_a_change_on_the_models_word_is_a_guess_to_confirm(answer, change):
    assert Parser(FakeLlm(answer)).parse(ODD) == Guessed(change)


def test_a_link_on_the_models_word_is_a_link_which_is_always_confirmed():
    assert Parser(FakeLlm({"intent": "link", "target": "Lisbon"})).parse(ODD) == Link("Lisbon")


def test_interview_commands_are_offered_only_during_an_interview():
    llm = FakeLlm({"intent": "recall"})
    Parser(llm).parse(ODD)
    assert not {"skip", "stop_interview"} & set(llm.offered)
    assert "start_interview" in llm.offered


@pytest.mark.parametrize(
    ("answer", "intent"),
    [
        ({"intent": "skip"}, Skip()),
        ({"intent": "stop_interview"}, StopInterview()),
    ],
)
def test_during_an_interview_the_model_can_skip_or_stop(answer, intent):
    llm = FakeLlm(answer, answers=False)
    assert Parser(llm).parse(ODD, answering=f"How did you meet {FRIEND}?") == intent
    assert "start_interview" not in llm.offered


def test_an_intent_not_on_offer_is_unknown():
    assert Parser(FakeLlm({"intent": "skip"})).parse(ODD) == Unknown(ODD)


def test_yes_or_no_is_offered_only_while_a_question_waits():
    llm = FakeLlm({"intent": "recall"})
    Parser(llm).parse(f"{NEIGHBOR}, the trip with Bob")
    assert "yes_or_no" not in llm.offered
    Parser(llm).parse(f"{NEIGHBOR}, the trip with Bob", confirming=True)
    assert "yes_or_no" in llm.offered


@pytest.mark.parametrize(
    ("said", "choice", "intent"),
    [("fo sho", "yes", Confirm(yes=True)), ("yes, thank you kindly", "yes", Confirm(yes=True)),
     ("I'd rather you didn't", "no", Confirm(yes=False))],
)  # fmt: skip
def test_the_model_answers_a_waiting_question_with_one_choice(said, choice, intent):
    llm = FakeLlm({"intent": "yes_or_no", "choice": choice})
    assert Parser(llm).parse(said, confirming=True) == intent


def test_a_yes_or_no_without_a_choice_is_not_understood():
    assert Parser(FakeLlm({"intent": "yes_or_no"})).parse(ODD, confirming=True) == Unknown(ODD)


def test_every_command_is_on_offer_outside_an_interview():
    llm = FakeLlm({"intent": "recall"})
    assert Parser(llm).parse(ODD) == Recall(ODD)
    assert set(llm.offered) == {
        "remember", "recall", "open", "follow", "back", "link", "delete", "undo", "rename", "fix", "add_page",
        "start_interview", "other",
    }  # fmt: skip
