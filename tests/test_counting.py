"""How many times something happened, and when it last did: counted note by note (design §9)."""

from datetime import datetime, timedelta, timezone

import pytest

from conftest import FakeLlm
from mymind.answering import Answers, Earlier
from mymind.core.card import CardDraft
from mymind.nlu.llm import LlmError
from mymind.recall import Searcher
from mymind.saying import replies_for

NOW = datetime(2026, 12, 19, 10, 0, tzinfo=timezone(timedelta(hours=-5)))
HOW_MANY = "How many times have I been climbing?"
WHEN_LAST = "When did I last go climbing?"
CLIMBS = ["2026-02-03", "2026-05-09", "2026-09-30"]


def note(memory, day, text="Went climbing.", title=None, created=NOW, **draft):
    draft = {"type": "event", "occurred": day, **draft}
    return memory.remember(CardDraft(title=title or f"Climb {day}", summary=text, raw=text, **draft), created)[1]


@pytest.fixture
def climbs(empty_memory):
    for day in CLIMBS:
        note(empty_memory, day)
    note(empty_memory, "2026-10-05", "Theo called off climbing.", "No climb")
    return empty_memory


def climbed(shown):
    return "called off" not in shown


def model(asks="how_many", tells=climbed, when=None, event="I went climbing", **kw):
    reply = {"found": True, "answer": "Read all at once.", "sources": []}
    return FakeLlm(reply=reply, asked={"asks": asks, "event": event, "when": when}, tells=tells, **kw)


def ask(memory, question, llm, **kw):
    return Answers(Searcher(memory), llm).answer(question, NOW, **kw)


def test_it_counts_the_notes_that_tell_of_it_and_says_when_the_latest_was(climbs):
    reply = ask(climbs, HOW_MANY, model())
    assert reply.text == "I count 3, the latest from September 30th."
    assert [m.date for m in reply.matches] == CLIMBS[::-1]
    assert reply.card == climbs.index.at(reply.matches[0].path).path


def test_one_is_said_as_one(empty_memory):
    note(empty_memory, "2026-12-18")
    assert ask(empty_memory, HOW_MANY, model()).text == "I count one, from yesterday."


def test_when_last_is_the_day_of_the_newest_note_that_tells_of_it(climbs):
    reply = ask(climbs, WHEN_LAST, model("when_last"))
    assert reply.text == "The last time was September 30th."


def test_the_model_sees_one_note_at_a_time_with_its_people_places_and_tags(empty_memory):
    note(
        empty_memory, "2026-05-09", "Evening at the gym.", "Climbing", people=["Theo"], places=["Summit"], tags=["wall"]
    )
    note(empty_memory, "2026-06-09")
    llm = model()
    ask(empty_memory, HOW_MANY, llm)
    shown = [asked for asked in llm.asked if "Evening at the gym." in asked]
    assert len(shown) == 1
    assert all(word in shown[0] for word in ("Climbing", "Theo", "Summit", "wall", "May 9th"))
    assert "Went climbing." not in shown[0]


@pytest.mark.parametrize(
    ("question", "count"),
    [("How many times have I been climbing since September?", "one"), ("How many times did I climb this year?", "3")],
)
def test_only_what_happened_in_the_time_asked_about_counts(climbs, question, count):
    note(climbs, "2025-12-20")  # written down this year, but it happened the year before
    assert ask(climbs, question, model()).text.startswith(f"I count {count},")


def test_what_is_still_to_come_doesnt_count(climbs):
    note(climbs, "2026-12-27")
    assert ask(climbs, HOW_MANY, model()).text.startswith("I count 3,")


def test_someone_elses_notes_dont_count(climbs):
    note(climbs, "2026-11-01", "Climbed with Zanele.", people=["Zanele"])
    note(climbs, "2026-11-08", "An hour on the wall.", "Wall", people=["Zanele"])  # shares no word with the question
    reply = ask(climbs, "How many times have I been climbing with Zanele?", model())
    assert reply.text == "I count 2, the latest from November 8th."


def test_what_is_written_as_one_word_is_found_when_it_is_asked_as_two(empty_memory):
    note(empty_memory, "2026-07-11", "Haircut on Mill Street.", "Summer")
    asked = model(event="I had my hair cut")
    assert ask(empty_memory, "How many times did I have my hair cut?", asked).text.startswith("I count one,")


def test_the_same_thing_noted_twice_counts_once_but_on_another_day_again(climbs):
    note(climbs, CLIMBS[0])
    note(climbs, "2026-10-09", title=f"Climb {CLIMBS[0]}")
    assert ask(climbs, HOW_MANY, model()).text.startswith("I count 4,")


@pytest.fixture
def advice(climbs):
    """A note with every word of the question: with no model for meaning, the search needs that."""
    note(climbs, "2026-11-11", "Ines says I've been climbing too many times a week.", "Advice")
    return climbs


def test_if_no_note_tells_of_it_the_question_is_answered_from_the_notes_found(advice):
    assert ask(advice, HOW_MANY, model(tells=lambda _: False)).text == "Read all at once."


def test_a_number_that_a_note_states_is_read_not_counted(advice):
    llm = model("other", event="")
    assert ask(advice, HOW_MANY, llm).text == "Read all at once."


def test_other_questions_dont_wait_for_an_extra_call(climbs):
    llm = model()
    ask(climbs, "Where did I go climbing?", llm)
    assert len(llm.asked) == 1


def test_in_a_language_with_no_phrases_the_model_tells_what_is_asked(climbs):
    llm = model(event="Went climbing")
    assert ask(climbs, "Wie oft war ich klettern?", llm, language="de").text.startswith("I count 3,")


@pytest.mark.parametrize("when", ["im Sommer", "im Mai"])
def test_a_time_that_code_cant_work_out_is_left_to_the_model(climbs, when):
    llm = model(when=when, event="Went climbing")
    assert ask(climbs, f"Wie oft war ich {when} klettern?", llm, language="de").text.startswith("I count 3,")
    assert any("Went climbing." in asked and when in asked for asked in llm.asked)


def test_a_year_by_itself_is_all_of_that_year(climbs):
    note(climbs, "2025-07-20")
    reply = ask(climbs, "How many times have I been climbing in 2025?", model(when="in 2025"))
    assert reply.text == "I count one, from July 20th, 2025."


@pytest.mark.parametrize("last_words", [LlmError("gone"), None])
def test_if_the_model_stops_answering_no_part_of_a_count_is_said(climbs, last_words):
    answers = iter([True])

    def tells(_shown):
        said = next(answers, last_words)
        if isinstance(said, Exception):
            raise said
        return said

    reply = ask(climbs, HOW_MANY, model(tells=tells))
    assert reply.text == replies_for("en")("couldnt_count")
    assert not reply.matches


def test_when_time_runs_out_it_says_at_least(climbs):
    answers = Answers(Searcher(climbs), model())
    clock = iter(range(0, 1000, 15))
    answers.counter.clock = lambda: next(clock)
    reply = answers.answer(HOW_MANY, NOW)
    assert reply.text.startswith("I count at least 2,")


def test_it_gives_up_on_notes_far_less_likely_than_those_that_count(empty_memory):
    for n in range(60):
        note(empty_memory, f"2026-0{n % 9 + 1}-1{n % 5}", f"Read about climbing in chapter {n}.", f"Book {n}")
    llm = model(tells=lambda _: False)
    ask(empty_memory, HOW_MANY, llm)
    assert len(llm.asked) < 30


def test_it_says_at_once_that_it_is_counting_if_that_will_take_a_while(climbs):
    said = []
    ask(climbs, HOW_MANY, model(), meanwhile=said.append)
    assert said == []
    for day in range(1, 9):
        note(climbs, f"2026-08-0{day}")
    ask(climbs, HOW_MANY, model(), meanwhile=said.append)
    assert said == ["Let me count."]


def test_a_follow_up_can_be_counted(climbs):
    llm = model(follow={"follows": True, "question": HOW_MANY})
    earlier = Earlier("Where did I go climbing?", "At the quarry.", ())
    assert ask(climbs, "And how many times?", llm, earlier=earlier).text.startswith("I count 3,")


@pytest.mark.parametrize(
    "question", ["What was Theo doing when I last climbed with him?", "What did we eat last time?"]
)
def test_a_question_that_only_mentions_the_last_time_is_answered_from_the_notes(climbs, question):
    assert not ask(climbs, question, model("when_last")).text.startswith("The last time was")


@pytest.mark.parametrize("question", ["When was the last time I climbed?", "How long is it since I last climbed?"])
def test_the_last_time_can_be_asked_for_in_other_words(climbs, question):
    assert ask(climbs, question, model("when_last")).text == "The last time was September 30th."


def test_each_note_is_checked_against_the_question_as_it_was_asked(climbs):
    question = "How many climbs have I been on?"  # the model may name only the topic, which says less
    llm = model(event="climbing")
    ask(climbs, question, llm)
    assert any("Went climbing." in asked and question in asked for asked in llm.asked)


def test_if_the_model_leaves_out_what_is_counted_the_question_itself_is_checked_against(climbs):
    llm = model(event="I ... with ...")
    ask(climbs, HOW_MANY, llm)
    assert any("Went climbing." in asked and HOW_MANY in asked for asked in llm.asked)
