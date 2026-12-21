"""Rules catch the common phrasings instantly, without a model."""

import pytest

from mymind.nlu.intents import (
    Back,
    Confirm,
    Fix,
    Follow,
    Link,
    NotAnAnswer,
    Open,
    Recall,
    Remember,
    Rename,
    Skip,
    StartInterview,
    StopInterview,
    Undo,
)
from mymind.nlu.rules import parse_rules
from mymind.testdata.seed import FRIEND, NEIGHBOR


@pytest.mark.parametrize(
    ("said", "text"),
    [
        ("Remember that Sam recommended the book Piranesi.", "Sam recommended the book Piranesi."),
        ("remember, the spare key is under the blue pot", "the spare key is under the blue pot"),
        ("Please remember to call Theo about the bike.", "call Theo about the bike."),
        ("Make a note that the boiler code is E4.", "the boiler code is E4."),
        ("Note: Priya's birthday is in March.", "Priya's birthday is in March."),
    ],
)
def test_remember_phrasings(said, text):
    intent = parse_rules(said)
    assert isinstance(intent, Remember)
    assert intent.text == text


@pytest.mark.parametrize("said", ["Yes.", "yeah", "Yes please", "Sure!", "go ahead", "OK"])
def test_yes(said):
    assert parse_rules(said) == Confirm(yes=True)


@pytest.mark.parametrize("said", ["No.", "nope", "No thanks", "cancel", "never mind"])
def test_no(said):
    assert parse_rules(said) == Confirm(yes=False)


@pytest.mark.parametrize(
    ("said", "intent"),
    [
        (f"Open {FRIEND}.", Open(FRIEND)),
        ("show me the Lisbon trip", Open("the Lisbon trip")),
        ("Follow Lisbon.", Follow("Lisbon")),
        ("follow the link to Grandma's house", Follow("Grandma's house")),
        ("Back.", Back()),
        ("go back", Back()),
        ("Undo.", Undo()),
        ("Undo that", Undo()),
        ("Link this to Grandma's house.", Link("Grandma's house")),
        ("link it to the Lisbon trip because we got lost there too", Link("the Lisbon trip", "we got lost there too")),
    ],
)
def test_navigation_linking_and_undo_are_recognised(said, intent):
    assert parse_rules(said) == intent


@pytest.mark.parametrize(
    ("said", "intent"),
    [
        ("Ask me something.", StartInterview()),
        ("ask me a question", StartInterview()),
        ("Can you ask me some questions?", StartInterview()),
        ("Interview me!", StartInterview()),
        ("Skip.", Skip()),
        ("skip it", Skip()),
        ("Next.", Skip()),
        ("next question", Skip()),
        ("Stop.", StopInterview()),
        ("That's enough.", StopInterview()),
        ("That\u2019s enough for now", StopInterview()),
        ("Not now.", StopInterview()),
        ("That wasn't an answer.", NotAnAnswer()),
        ("that was not an answer", NotAnAnswer()),
        ("That's not an answer!", NotAnAnswer()),
    ],
)
def test_the_interview_is_started_skipped_and_stopped_by_rules(said, intent):
    assert parse_rules(said) == intent


@pytest.mark.parametrize(
    ("said", "intent"),
    [
        ("No, call it Lost in Alfama.", Rename("Lost in Alfama")),
        ("rename it to Paella night", Rename("Paella night")),
        (f"No, that was {NEIGHBOR}, not {FRIEND}.", Fix(wrong=FRIEND, right=NEIGHBOR)),
        ("It was Tuesday not Monday", Fix(wrong="Monday", right="Tuesday")),
        ("I said Rafa, not Raffa", Fix(wrong="Raffa", right="Rafa")),
    ],
)
def test_corrections_are_recognised(said, intent):
    assert parse_rules(said) == intent


@pytest.mark.parametrize("said", ["That reminds me of the Lisbon trip.", "this reminds me of Grandma's house"])
def test_that_reminds_me_is_a_memory_linked_to_what_was_just_talked_about(said):
    intent = parse_rules(said)
    assert isinstance(intent, Remember)
    assert intent.text == said
    assert intent.link_to_focus


@pytest.mark.parametrize(
    "said",
    [
        f"What movie did I watch with {FRIEND}?",
        "Who recommended Piranesi",
        "Tell me what Elena said about leadership.",
        f"Lisbon, the trip with {FRIEND}?",
    ],
)
def test_questions_are_recall(said):
    assert parse_rules(said) == Recall(question=said)


@pytest.mark.parametrize(
    "said",
    [
        f"The other day I watched a movie with {FRIEND}.",  # no trigger word: the model decides
        "Remember",  # nothing to remember
        "Yes, and also the cat needs feeding",  # not a bare yes
        "I remember that summer fondly",  # "remember" not at the start
    ],
)
def test_everything_else_goes_to_the_model(said):
    assert parse_rules(said) is None


def test_an_idea_said_as_such_is_saved_as_an_idea():
    assert parse_rules("Idea: a voice note app that links memories together.") == Remember(
        text="a voice note app that links memories together.", type="idea"
    )
