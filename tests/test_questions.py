"""What "ask me something" asks about: gaps in what you've remembered (design §14, item 9)."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from mymind.core.card import CardDraft, EntityKind
from mymind.core.service import MemoryService
from mymind.interview import Interview
from mymind.questions import REST, VaultQuestions

NOW = datetime(2026, 12, 19, 10, 0, tzinfo=timezone(timedelta(hours=-5)))


@pytest.fixture
def memory(tmp_path):
    (tmp_path / "vault").mkdir()
    m = MemoryService(tmp_path / "vault", tmp_path / "s", history=False)
    m.scan()
    yield m
    m.close()


class Clock:
    def __init__(self):
        self.now = NOW

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


def card(memory, title, *, people=(), places=(), summary="", type="thought", occurred="2026-12-01"):
    memory.remember(
        CardDraft(title, summary or title, type=type, occurred=occurred, people=list(people), places=list(places))
    )


def page(memory, kind, name, notes=""):
    rel = memory.add_entity(kind, name)
    if notes:
        memory.edit_card(rel, lambda c: replace(c, summary=notes), "notes")


def questions(memory, tmp_path, clock):
    return VaultQuestions(memory.index, tmp_path / "asked.json", now=clock)


def first_questions(source, n=10):
    """The opening question of each subject, in the order they'd be asked in one interview."""
    asked, covered = [], []
    while len(asked) < n and (ask := source.new_subject(avoid=covered)):
        asked.append(ask.text)
        covered.append(ask.subject)
    return asked


def test_an_empty_vault_has_nothing_to_ask(memory, tmp_path, clock):
    assert questions(memory, tmp_path, clock).new_subject() is None


def test_someone_mentioned_often_is_asked_how_you_met_most_mentioned_first(memory, tmp_path, clock):
    for i in range(3):
        card(memory, f"Climbing {i}", people=["Bob"])
    for i in range(2):
        card(memory, f"Lunch {i}", people=["Alice"])
    card(memory, "Coffee", people=["Charlie"])  # once: not often
    assert first_questions(questions(memory, tmp_path, clock)) == ["How did you meet Bob?", "How did you meet Alice?"]


def test_someone_whose_notes_say_how_you_met_is_not_asked(memory, tmp_path, clock):
    page(memory, EntityKind.PERSON, "Bob", "Met at the climbing gym.")
    card(memory, "Climbing", people=["Bob"])
    card(memory, "Bouldering", people=["Bob"])
    card(memory, "Lunch", people=["Alice"])
    card(memory, "Alice's party", people=["Alice"], summary="The night we first met, at Charlie's.")
    assert first_questions(questions(memory, tmp_path, clock)) == []


@pytest.mark.parametrize(
    ("notes", "asked"),
    [
        ("Friend from college.", False),
        ("Childhood friend.", False),
        ("Coworker on the design team.", False),
        ("Big jazz fan.", True),
    ],
)
def test_a_friend_from_somewhere_is_known_already(memory, tmp_path, clock, notes, asked):
    page(memory, EntityKind.PERSON, "Bob", notes)
    card(memory, "Climbing", people=["Bob"])
    card(memory, "Bouldering", people=["Bob"])
    assert first_questions(questions(memory, tmp_path, clock)) == (["How did you meet Bob?"] if asked else [])


@pytest.mark.parametrize(("name", "notes"), [("Grandma Rose", ""), ("Mom", ""), ("Ellen", "Cousin, on Dad's side.")])
def test_family_is_asked_for_a_memory_not_how_you_met(memory, tmp_path, clock, name, notes):
    page(memory, EntityKind.PERSON, name, notes)
    card(memory, "Lunch", people=[name])
    card(memory, "Phone call", people=[name])
    assert first_questions(questions(memory, tmp_path, clock)) == [f"What's a favorite memory of {name}?"]


def test_an_alias_counts_as_the_same_person(memory, tmp_path, clock):
    rel = memory.add_entity(EntityKind.PERSON, "Robert")
    memory.edit_card(rel, lambda c: replace(c, meta={**c.meta, "aliases": ["Bob"]}), "alias")
    card(memory, "Climbing", people=["Bob"])
    card(memory, "Bouldering", people=["Robert"])
    assert first_questions(questions(memory, tmp_path, clock)) == ["How did you meet Robert?"]


def test_a_place_with_no_story_is_asked_about(memory, tmp_path, clock):
    page(memory, EntityKind.PLACE, "The lake house")  # no card about it
    card(memory, "Walked by the old mill", places=["The old mill"])  # one passing mention
    card(memory, "Picnic", places=["The park"])
    card(memory, "Kite flying", places=["The park"])  # two cards: it has a story
    assert first_questions(questions(memory, tmp_path, clock)) == [
        "What's the story behind The lake house?",
        "What's the story behind The old mill?",
    ]


def test_an_event_with_no_date_is_asked_when_it_happened(memory, tmp_path, clock):
    card(memory, "Saw the northern lights", type="event", occurred=None)
    card(memory, "Tea is better than coffee", type="thought", occurred=None)  # not something that happened
    card(memory, "Ran a 10k", type="event")
    assert first_questions(questions(memory, tmp_path, clock)) == ["When did this happen: Saw the northern lights?"]


def test_kinds_of_gap_take_turns(memory, tmp_path, clock):
    for i in range(2):
        card(memory, f"Climbing {i}", people=["Bob"])
        card(memory, f"Lunch {i}", people=["Alice"])
    page(memory, EntityKind.PLACE, "The lake house")
    card(memory, "Saw the northern lights", type="event", occurred=None)
    assert first_questions(questions(memory, tmp_path, clock)) == [
        "How did you meet Alice?",
        "What's the story behind The lake house?",
        "When did this happen: Saw the northern lights?",
        "How did you meet Bob?",
    ]


def test_each_subject_has_two_follow_ups(memory, tmp_path, clock):
    card(memory, "Climbing", people=["Bob"])
    card(memory, "Bouldering", people=["Bob"])
    interview = Interview.start(questions(memory, tmp_path, clock))
    assert interview is not None
    assert interview.question.text == "How did you meet Bob?"
    assert interview.answered("At the gym.").text == "What do you and Bob like doing together?"
    assert interview.answered("Climbing.").text == "What's a moment with Bob you'd like to keep?"
    assert interview.answered("Topping out on the arete.") is None


def test_an_answered_question_is_never_asked_again(memory, tmp_path, clock):
    card(memory, "Climbing", people=["Bob"])
    card(memory, "Bouldering", people=["Bob"])
    interview = Interview.start(questions(memory, tmp_path, clock))
    assert interview is not None
    interview.answered("At the gym.")
    again = Interview.start(questions(memory, tmp_path, clock))  # later: a new interview, a restarted server
    assert again is not None
    assert again.question.text == "What do you and Bob like doing together?"  # the first not yet answered


def test_a_question_left_unanswered_can_come_back(memory, tmp_path, clock):
    card(memory, "Climbing", people=["Bob"])
    card(memory, "Bouldering", people=["Bob"])
    assert Interview.start(questions(memory, tmp_path, clock)) is not None  # asked, then "stop"
    again = Interview.start(questions(memory, tmp_path, clock))
    assert again is not None
    assert again.question.text == "How did you meet Bob?"


def test_a_skipped_subject_rests_for_a_while(memory, tmp_path, clock):
    card(memory, "Climbing", people=["Bob"])
    card(memory, "Bouldering", people=["Bob"])
    interview = Interview.start(questions(memory, tmp_path, clock))
    assert interview is not None
    assert interview.skip() is None
    clock.now += REST - timedelta(days=1)
    assert Interview.start(questions(memory, tmp_path, clock)) is None
    clock.now += timedelta(days=2)
    again = Interview.start(questions(memory, tmp_path, clock))
    assert again is not None
    assert again.question.text == "How did you meet Bob?"
