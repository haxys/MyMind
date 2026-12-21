"""The phrase file catches the common phrasings instantly, without a model (design §8.1)."""

import pytest

from mymind.nlu.intents import (
    Back,
    Confirm,
    Delete,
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
from mymind.nlu.phrasebook import PhraseBook, PhraseFileError, phrases_for
from mymind.nlu.registry import Situation
from mymind.testdata.seed import FRIEND, NEIGHBOR

ENGLISH = phrases_for("en")


def parse_rules(said: str, *, confirming: bool = False):
    return ENGLISH.match(said, Situation(confirming=confirming))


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
        ("Delete this.", Delete(None)),
        ("delete that card", Delete(None)),
        ("Remove it, please.", Delete(None)),
        ("Erase this note", Delete(None)),
        ("Delete Rafael's paella.", Delete("Rafael's paella")),
        (f"please delete the page for {FRIEND}", Delete(f"the page for {FRIEND}")),
    ],
)
def test_delete_is_recognised(said, intent):
    assert parse_rules(said) == intent


@pytest.mark.parametrize("said", [f"Remove {FRIEND} from this card.", "Forget it.", "Delete"])
def test_other_uses_of_those_words_are_not_a_delete(said):
    assert not isinstance(parse_rules(said), Delete)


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


@pytest.mark.parametrize(
    ("said", "summary"),
    [
        ("Remember that the spare key is under the pot.", "The spare key is under the pot."),
        ("Idea: a bench for the garden", "A bench for the garden"),
        ("we got lost in Alfama", "We got lost in Alfama"),
    ],
)
def test_a_summary_is_what_was_said_without_the_trigger_words(said, summary):
    assert ENGLISH.summary_of(said) == summary


GERMAN = """
- intent: remember
  patterns: ['^(?:merk dir|notiere)(?:,?\\s+dass)?\\s+(?P<text>\\S.*)$']
- intent: undo
  words: [rückgängig, mach das rückgängig]
- intent: open
  patterns: ['^(?:öffne|zeig mir)\\s+(?P<target>\\S.*?)[.!?]*$']
- intent: agree
  words: [ja, genau]
  when: confirming
"""


def test_another_language_is_a_phrase_file():
    german = PhraseBook.from_yaml(GERMAN)
    assert german.match("Merk dir, dass der Schlüssel unter dem Topf liegt.") == Remember(
        text="der Schlüssel unter dem Topf liegt."
    )
    assert german.match("Mach das rückgängig!") == Undo()
    assert german.match(f"Zeig mir {FRIEND}.") == Open(FRIEND)
    assert german.match("Remember that it rained.") is None


def test_a_phrase_for_a_waiting_question_counts_only_while_one_waits():
    german = PhraseBook.from_yaml(GERMAN)
    assert german.match("Ja.") is None
    assert german.match("Ja.", Situation(confirming=True)) == Confirm(yes=True)


def test_a_language_without_a_phrase_file_leaves_everything_to_the_model():
    assert phrases_for("xx").match("Remember that it rained.") is None


@pytest.mark.parametrize(
    "bad",
    [
        "- intent: teleport\n  words: [beam me up]",  # no such intent
        "- intent: open\n  patterns: ['(unclosed']",  # not a regular expression
        "- intent: open",  # nothing to match
        "- intent: open\n  patterns: ['^open (?P<colour>.+)$']",  # open has no such slot
    ],
)
def test_a_broken_phrase_file_is_caught_when_it_is_loaded(bad):
    with pytest.raises(PhraseFileError):
        PhraseBook.from_yaml(bad)
