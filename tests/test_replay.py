""" "Take me back to Lisbon": notes read out as they were said, oldest first, one at a time."""

from datetime import datetime, timedelta, timezone

import pytest

from conftest import FakeLlm
from mymind.assistant import Assistant
from mymind.core.card import CardDraft, EntityKind
from mymind.nlu.parser import Parser

NOW = datetime(2026, 12, 19, 10, 0, tzinfo=timezone(timedelta(hours=-5)))
NOTHING = "I don't have anything to read out about that."


@pytest.fixture
def memory(empty_memory):
    return empty_memory


@pytest.fixture
def say(memory):
    a = Assistant(memory, Parser(FakeLlm({"intent": "other"})))

    def said(text, after=timedelta(0)):
        return a.handle(text, "air", NOW + after)

    return said


def note(memory, text, day, *, places=(), people=(), happened=None, type="event"):
    """Something said on `day`."""
    when = datetime.fromisoformat(f"{day}T18:00:00-05:00")
    title = " ".join(text.split()[:4])
    draft = CardDraft(
        title, text, f"Remember that {text}", type, happened or day, places=list(places), people=list(people)
    )
    return memory.remember(draft, when)[1]


@pytest.fixture
def lisbon(memory):
    note(memory, "we got lost in Alfama.", "2023-05-15", places=["Lisbon"])
    note(memory, "yesterday we landed in the rain.", "2023-05-14", places=["Lisbon"], happened="2023-05-13")
    note(memory, "the custard tarts were still warm.", "2023-05-17", places=["Lisbon"])
    note(memory, "the temples were quiet.", "2024-04-02", places=["Kyoto"])


def replayed(say, first):
    """Every reply of a replay, to the end."""
    replies = [say(first)]
    while replies[-1].asks:
        replies.append(say("next"))
    return [r.text for r in replies]


def test_notes_are_read_as_they_were_said_oldest_first_with_the_day_they_were_said(lisbon, say):
    assert replayed(say, "Take me back to Lisbon.") == [
        "3 notes, oldest first. May 14th, 2023: Yesterday we landed in the rain. Next?",
        "May 15th, 2023: We got lost in Alfama. Next?",
        "May 17th, 2023: The custard tarts were still warm.",
    ]


@pytest.mark.parametrize("go_on", ["next", "yes", "Skip."])
def test_it_waits_to_be_told_to_go_on(lisbon, say, go_on):
    first = say("Take me back to Lisbon.")
    assert first.asks
    assert first.waits_s
    assert "Alfama" in say(go_on).text


@pytest.mark.parametrize("enough", ["stop", "no", "that's enough"])
def test_stop_ends_it(lisbon, say, enough):
    say("Take me back to Lisbon.")
    reply = say(enough)
    assert reply.text == "OK."
    assert not reply.asks
    assert say("next").text == "There's no question to skip."


def test_it_ends_by_itself_when_nothing_is_said(lisbon, say):
    say("Take me back to Lisbon.")
    assert say("next", after=timedelta(minutes=3)).text == "There's no question to skip."


def test_saying_something_else_ends_it(lisbon, say):
    say("Take me back to Lisbon.")
    assert not say("Where were the custard tarts?").asks
    assert say("next").text == "There's no question to skip."


def test_something_misheard_leaves_it_waiting(lisbon, say):
    say("Take me back to Lisbon.")
    assert say("Mumble.").asks
    assert "Alfama" in say("next").text


def test_our_trip_to_somewhere_is_all_of_it(lisbon, say):
    assert say("Take me back to our trip to Lisbon.").text.startswith("3 notes")


@pytest.mark.parametrize("when", ["May 2023", "in May 2023"])
def test_a_month_is_everything_from_it(memory, lisbon, say, when):
    note(memory, "Theo taught me to juggle.", "2023-05-02", people=["Theo"])
    note(memory, "last month I saw a whale.", "2023-05-03", happened="2023-04-10")
    texts = replayed(say, f"Take me back to {when}.")
    assert len(texts) == 4
    assert "juggle" in texts[0]
    assert not any("whale" in t for t in texts)


def test_someone_whose_name_is_a_month_is_not_the_month(memory, say):
    note(memory, "June showed me her garden.", "2024-02-02", people=["June"])
    note(memory, "the lake was warm.", "2026-06-02")
    assert replayed(say, "Take me back to June.") == ["1 note. February 2nd, 2024: June showed me her garden."]


def test_something_with_no_page_is_found_by_its_words(memory, lisbon, say):
    note(memory, "we danced all night at the wedding.", "2022-08-06")
    assert "danced" in say("Take me back to the wedding.").text


def test_a_long_story_is_at_most_five_notes_from_its_start_to_its_end(memory, say):
    for day in range(1, 21):
        note(memory, f"lap {day} of the pool.", f"2024-03-{day:02}", places=["Blue Lagoon"])
    texts = replayed(say, "Take me back to Blue Lagoon.")
    assert len(texts) == 5
    assert "Lap 1 of" in texts[0]
    assert "Lap 20 of" in texts[-1]


def test_a_long_note_is_cut_at_the_end_of_a_sentence_and_says_there_is_more(memory, say):
    note(memory, "we sailed. " + "The wind was up and the sea was grey. " * 20, "2024-03-01", places=["Cork"])
    said = say("Take me back to Cork.").text
    assert said.endswith("the sea was grey. There's more in the note.")
    assert len(said.split()) < 80


def test_plans_are_not_memories(memory, say):
    note(memory, "renew the visa for Kyoto.", "2026-12-01", places=["Kyoto"], type="task")
    note(memory, "I fly to Kyoto in March.", "2026-12-02", places=["Kyoto"], happened="2027-03-01")
    assert say("Take me back to Kyoto.").text == NOTHING


def test_nowhere_known_takes_you_nowhere_else(memory, lisbon, say):
    memory.add_entity(EntityKind.PLACE, "Oslo")
    assert say("Take me back to Oslo.").text == NOTHING


# ---------------------------------------------------------------- "What did I think of it at the time?"
def test_what_i_thought_at_the_time_reads_the_notes_themselves(lisbon, say):
    texts = replayed(say, "What did I think of Lisbon at the time?")
    assert texts[0] == "3 notes, oldest first. May 14th, 2023: Yesterday we landed in the rain. Next?"
    assert len(texts) == 3


def test_it_is_what_was_just_asked_about(lisbon, say):
    say("When did I go to Lisbon?")
    assert "landed in the rain" in say("What did I think of it at the time?").text


def test_with_nothing_asked_before_it_asks_what_is_meant(lisbon, say):
    reply = say("What did I think of it at the time?")
    assert reply.text == "Say who, where or when to take you back to."
    assert not reply.asks


def test_what_i_think_now_is_an_ordinary_question(lisbon, say):
    assert "oldest first" not in say("What do I think of Lisbon?").text


def test_the_model_can_understand_it_in_other_words(memory, lisbon):
    a = Assistant(memory, Parser(FakeLlm({"intent": "replay", "subject": "Lisbon"})))
    assert a.handle("I want to relive Lisbon", "air", NOW).text.startswith("3 notes")
