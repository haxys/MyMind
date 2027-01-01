"""The model chooses from every intent MyMind has, each declared once (design §8.1)."""

import pytest

from conftest import FakeLlm
from mymind.nlu.intents import (
    Confirm,
    Delete,
    Guessed,
    Recall,
    Remember,
    Skip,
    StartInterview,
    StopInterview,
    Undo,
    Unknown,
)
from mymind.nlu.parser import Parser
from mymind.nlu.phrasebook import PhraseBook
from mymind.testdata.seed import FRIEND, NEIGHBOR

# Said in words no rule knows, so only the model can tell what they mean.
ODD = "Lisbon, the trip with Bob"


@pytest.mark.parametrize(
    ("answer", "intent"),
    [
        ({"intent": "delete", "target": "Lisbon"}, Delete("Lisbon")),
        ({"intent": "start_interview"}, StartInterview()),
    ],
)
def test_the_model_can_choose_any_command(answer, intent):
    assert Parser(FakeLlm(answer)).parse(ODD) == intent


@pytest.mark.parametrize(("flag", "about_me"), [(True, True), (False, False), ("yes", False), (None, False)])
def test_a_memory_is_about_you_only_when_the_model_says_so_plainly(flag, about_me):
    said = "My name is Bob."
    intent = Parser(FakeLlm({"intent": "remember", "about_me": flag})).parse(said)
    assert intent == Remember(text=said, about_me=about_me)


def test_telling_your_name_is_no_command_of_its_own():
    llm = FakeLlm({"intent": "remember"})
    Parser(llm).parse("Call me Bob.")
    assert "i_am" not in llm.offered


def test_an_undo_on_the_models_word_is_a_guess_to_confirm():
    assert Parser(FakeLlm({"intent": "undo"})).parse(ODD) == Guessed(Undo())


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


def test_yes_and_no_are_offered_only_while_a_question_waits():
    llm = FakeLlm({"intent": "recall"})
    Parser(llm).parse(f"{NEIGHBOR}, the trip with Bob")
    assert not {"agree", "decline"} & set(llm.offered)
    Parser(llm).parse(f"{NEIGHBOR}, the trip with Bob", confirming=True)
    assert {"agree", "decline"} <= set(llm.offered)


@pytest.mark.parametrize(
    ("said", "answer", "intent"),
    [("fo sho", "agree", Confirm(yes=True)), ("I'd rather you didn't", "decline", Confirm(yes=False))],
)
def test_the_model_answers_a_waiting_question_in_any_words(said, answer, intent):
    assert Parser(FakeLlm({"intent": answer})).parse(said, confirming=True) == intent


def test_every_command_is_on_offer_outside_an_interview():
    llm = FakeLlm({"intent": "recall"})
    assert Parser(llm).parse(ODD) == Recall(ODD)
    assert set(llm.offered) == {
        "remember", "recall", "delete", "replay", "keep_quiet", "undo", "wrong", "start_interview", "other",
    }  # fmt: skip


def test_while_a_yes_or_no_waits_only_an_answer_a_note_or_a_question_is_offered():
    llm = FakeLlm({"intent": "delete", "target": "it"})
    assert Parser(llm).parse("I'd rather not, leave it", confirming=True) == Unknown("I'd rather not, leave it")
    assert set(llm.offered) == {"remember", "recall", "agree", "decline", "other"}


@pytest.mark.parametrize("said", ["Wer hat mir Piranesi empfohlen?", "¿Quién me recomendó Piranesi?"])
def test_a_question_in_any_language_is_a_question_without_asking_the_model(said):
    llm = FakeLlm({"intent": "remember"})
    assert Parser(llm, phrasebook=lambda _l: PhraseBook()).parse(said, language="de") == Recall(said)
    assert llm.asked == []
