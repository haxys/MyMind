"""Turning spoken time phrases into the date a memory happened, measured from when you spoke."""

from datetime import date, datetime, timedelta, timezone

import pytest

from mymind.nlu.when import find_when, resolve_when, when_window
from mymind.testdata.seed import FRIEND, NEIGHBOR

SPOKEN = datetime(2026, 12, 19, 10, 0, tzinfo=timezone(timedelta(hours=-5)))  # a Saturday morning


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("today", date(2026, 12, 19)),
        ("this morning", date(2026, 12, 19)),
        ("tonight", date(2026, 12, 19)),
        ("yesterday", date(2026, 12, 18)),
        ("last night", date(2026, 12, 18)),
        ("2 days ago", date(2026, 12, 17)),
        ("three days ago", date(2026, 12, 16)),
        ("last Tuesday", date(2026, 12, 15)),
        ("on Wednesday", date(2026, 12, 16)),  # a bare weekday means the most recent one
        ("December 3rd", date(2026, 12, 3)),
        ("last week", date(2026, 12, 12)),
        ("the other day", date(2026, 12, 16)),  # vague: a few days ago
        ("tomorrow", date(2026, 12, 20)),  # plans are memories too
        ("next Tuesday", date(2026, 12, 22)),
        ("three weeks ago", date(2026, 11, 28)),
        ("a week ago", date(2026, 12, 12)),
        ("a couple of days ago", date(2026, 12, 17)),
        ("two months ago", date(2026, 10, 19)),
        ("a year ago", date(2025, 12, 19)),
        ("the 4th", date(2026, 12, 4)),
        ("on the 27th", date(2026, 11, 27)),
    ],
)
def test_phrases_resolve_from_when_you_spoke(phrase, expected):
    assert resolve_when(phrase, SPOKEN) == expected


@pytest.mark.parametrize("phrase", [None, "", "banana", "recently", "at some point", "last summer", "since June 5th"])
def test_no_date_when_there_is_none(phrase):
    assert resolve_when(phrase, SPOKEN) is None


@pytest.mark.parametrize(
    ("text", "phrase"),
    [
        ("remember that yesterday I had coffee with Sam", "yesterday"),
        (f"The other day I watched a movie with {FRIEND}", "The other day"),
        ("we went climbing last Tuesday", "last Tuesday"),
        ("I met Priya 2 days ago at the market", "2 days ago"),
        ("on December 3rd the boiler broke", "December 3rd"),
        ("I saw Priya a couple of weeks ago", "a couple of weeks ago"),
        ("Sam recommended Piranesi", None),
        ("I should call Theo next week", None),  # not a date we resolve; leave it to the LLM
    ],
)
def test_finding_the_time_phrase_without_a_model(text, phrase):
    assert find_when(text) == phrase


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("on Monday", date(2026, 12, 21)),  # "call the dentist on Monday": the coming one
        ("Monday", date(2026, 12, 21)),
        ("next Monday", date(2026, 12, 21)),
        ("this Friday", date(2026, 12, 25)),
    ],
)
def test_plans_look_forward(phrase, expected):
    assert resolve_when(phrase, SPOKEN, future=True) == expected


def test_this_weekday_means_the_coming_one():
    assert resolve_when("this Friday", SPOKEN) == date(2026, 12, 25)


D = date


@pytest.mark.parametrize(
    ("phrase", "window"),
    [
        ("yesterday", (D(2026, 12, 18), D(2026, 12, 18))),
        ("on Wednesday", (D(2026, 12, 16), D(2026, 12, 16))),
        ("December 15th", (D(2026, 12, 15), D(2026, 12, 15))),
        ("the other day", (D(2026, 12, 9), D(2026, 12, 18))),  # one to ten days ago
        ("recently", (D(2026, 11, 19), D(2026, 12, 19))),
        ("lately", (D(2026, 11, 19), D(2026, 12, 19))),
        ("three days ago", (D(2026, 12, 15), D(2026, 12, 17))),  # give or take a day
        ("this week", (D(2026, 12, 14), D(2026, 12, 19))),
        ("last week", (D(2026, 12, 7), D(2026, 12, 13))),
        ("this month", (D(2026, 12, 1), D(2026, 12, 19))),
        ("last month", (D(2026, 11, 1), D(2026, 11, 30))),
        ("last year", (D(2025, 1, 1), D(2025, 12, 31))),
        ("in March", (D(2026, 3, 1), D(2026, 3, 31))),
        ("last January", (D(2026, 1, 1), D(2026, 1, 31))),
        ("in March 2024", (D(2024, 3, 1), D(2024, 3, 31))),
        ("three weeks ago", (D(2026, 11, 25), D(2026, 12, 1))),  # give or take a few days
        ("two months ago", (D(2026, 10, 4), D(2026, 11, 3))),  # give or take a fortnight
        ("two years ago", (D(2024, 1, 1), D(2024, 12, 31))),
        ("last summer", (D(2026, 6, 1), D(2026, 8, 31))),
        ("in the fall", (D(2026, 9, 1), D(2026, 11, 30))),
        ("last winter", (D(2025, 12, 1), D(2026, 2, 28))),  # this one has only begun
        ("this winter", (D(2026, 12, 1), D(2026, 12, 19))),
        ("since June", (D(2026, 6, 1), D(2026, 12, 19))),
        ("since last month", (D(2026, 11, 1), D(2026, 12, 19))),
        ("since June 5th", (D(2026, 6, 5), D(2026, 12, 19))),
        ("since 2024", (D(2024, 1, 1), D(2026, 12, 19))),
        ("since last summer", (D(2026, 6, 1), D(2026, 12, 19))),
        ("between May and July", (D(2026, 5, 1), D(2026, 7, 31))),
        ("between November and February", (D(2025, 11, 1), D(2026, 2, 28))),  # the latest that has happened
        ("between Friday and Monday", (D(2026, 12, 11), D(2026, 12, 14))),
        ("between May 2023 and June 2024", (D(2023, 5, 1), D(2024, 6, 30))),
    ],
)
def test_questions_search_a_window_of_days(phrase, window):
    assert when_window(phrase, SPOKEN) == window


def test_no_window_without_a_time_phrase():
    assert when_window(None, SPOKEN) is None
    assert when_window("banana", SPOKEN) is None


@pytest.mark.parametrize(
    ("text", "phrase"),
    [
        ("What movie did I rewatch by myself last month?", "last month"),
        (f"What's new with {NEIGHBOR} lately?", "lately"),
        ("What did we do in March?", "in March"),
        ("Who may come to dinner?", None),  # "may" is not the month
        ("What did I do three weeks ago?", "three weeks ago"),
        ("What did I read last summer?", "last summer"),
        ("How many books have I finished since June?", "since June"),
        ("What have I done since last Tuesday?", "since last Tuesday"),
        ("Where was I between May and July?", "between May and July"),
        ("What's the difference between Sam and Samantha?", None),
        ("What have I learned since I moved?", None),
    ],
)
def test_finding_question_time_phrases(text, phrase):
    assert find_when(text) == phrase


# ---------------------------------------------------------------- other languages (design §8.1)
@pytest.mark.parametrize(
    ("phrase", "language", "day"),
    [
        ("vorgestern", "de", date(2026, 12, 17)),
        ("gestern", "de", date(2026, 12, 18)),
        ("am 3. Dezember", "de", date(2026, 12, 3)),
        ("ayer", "es", date(2026, 12, 18)),
        ("letzten Dienstag", "de", date(2026, 12, 15)),
    ],
)
def test_a_time_phrase_in_another_language_is_resolved_too(phrase, language, day):
    assert resolve_when(phrase, SPOKEN, language=language) == day
    assert when_window(phrase, SPOKEN, language=language) == (day, day)


def test_english_words_are_not_read_as_another_languages_dates():
    assert resolve_when("banana", SPOKEN, language="de") is None


def test_time_phrases_are_only_found_in_english_text():
    """Elsewhere the model copies the phrase (finding it in code would need each language's table)."""
    assert find_when("Gestern war ich in Lissabon.", language="de") is None
