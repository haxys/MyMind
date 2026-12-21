"""What MyMind says comes from a reply file per language, checked against English (design §8.1)."""

from datetime import date, datetime, timedelta, timezone

import pytest
import yaml

from mymind.assistant import Assistant
from mymind.core.service import MemoryService
from mymind.nlu.parser import Parser
from mymind.nlu.phrasebook import phrases_for
from mymind.saying import Replies, ReplyFileError, languages, replies_for

ENGLISH = replies_for("en")
TODAY = date(2026, 12, 19)  # a Saturday
SPOKEN = datetime(2026, 12, 19, 10, 0, tzinfo=timezone(timedelta(hours=-5)))


def english_entries():
    from importlib import resources

    return yaml.safe_load(resources.files("mymind").joinpath("replies", "en.yaml").read_text(encoding="utf-8"))


def german(**changes):
    """A German reply file: English with some entries in German (a real file would have them all)."""
    entries = {**english_entries(), **changes}
    return Replies.from_yaml("de", yaml.safe_dump(entries, allow_unicode=True), ENGLISH)


GERMAN_DATES = {
    "today": "Heute",
    "yesterday": "Gestern",
    "tomorrow": "Morgen",
    "date_this_week": "{weekday}, den {day}",
    "date_this_year": "{day} {month}",
    "date_other_year": "{day} {month} {year}",
    "ordinal": {"other": "{n}."},
    "cards": {"one": "{n} Karte", "other": "{n} Karten"},
}


@pytest.mark.parametrize(
    ("day", "said"),
    [
        (date(2026, 12, 19), "Today"),
        (date(2026, 12, 18), "Yesterday"),
        (date(2026, 12, 17), "Thursday the 17th"),
        (date(2026, 10, 2), "October 2nd"),
        (date(2026, 10, 11), "October 11th"),
        (date(2023, 5, 23), "May 23rd, 2023"),
    ],
)
def test_dates_are_said_the_way_people_say_them(day, said):
    assert ENGLISH.date(day, TODAY) == said


def test_another_language_says_dates_its_own_way():
    de = german(**GERMAN_DATES)
    assert de.date(date(2026, 12, 17), TODAY) == "Donnerstag, den 17."
    assert de.date(date(2023, 5, 23), TODAY) == "23. Mai 2023"
    assert de.date(date(2026, 12, 18), TODAY) == "Gestern"


def test_a_number_takes_the_languages_plural_form():
    assert ENGLISH.count("cards", 1) == "1 card"
    assert ENGLISH.count("cards", 2) == "2 cards"
    de = german(**GERMAN_DATES)
    assert de.count("cards", 1) == "1 Karte"
    assert de.count("cards", 3) == "3 Karten"


def test_lists_are_joined_the_languages_way():
    assert german(**GERMAN_DATES).join(["Alice", "Bob", "Charlie"]) == "Alice, Bob und Charlie"


def test_first_person_in_your_notes_is_said_back_as_second_person():
    assert ENGLISH.second_person('My wife said "I love it" to me') == 'your wife said "I love it" to you'


def test_a_reply_file_missing_an_entry_is_refused():
    entries = english_entries()
    del entries["saved"]
    with pytest.raises(ReplyFileError, match="saved"):
        Replies.from_yaml("de", yaml.safe_dump(entries), ENGLISH)


def test_a_reply_file_with_the_wrong_placeholders_is_refused():
    with pytest.raises(ReplyFileError, match="saved"):
        german(saved="Gespeichert: {titel}")


def test_a_reply_with_forms_needs_an_other_form():
    with pytest.raises(ReplyFileError, match="cards"):
        german(cards={"one": "{n} Karte"})


def test_your_own_reply_file_is_used(tmp_path):
    entries = {**english_entries(), "saved": "Gespeichert: {title}"}
    (tmp_path / "de.yaml").write_text(yaml.safe_dump(entries, allow_unicode=True), encoding="utf-8")
    assert replies_for("de", tmp_path)("saved", title="Arrival.") == "Gespeichert: Arrival."
    assert "de" in languages(tmp_path)


def test_a_broken_reply_file_of_yours_is_answered_in_english(tmp_path):
    (tmp_path / "fr.yaml").write_text("saved: Enregistré", encoding="utf-8")
    assert replies_for("fr", tmp_path) is ENGLISH


def test_a_language_without_a_reply_file_is_answered_in_english():
    assert replies_for("xx") is ENGLISH
    assert "en" in languages()


@pytest.fixture
def memory(vault, tmp_path):
    m = MemoryService(vault, tmp_path / "s", commit_quiet_s=60)
    m.scan()
    yield m
    m.close()


def test_each_device_is_answered_in_its_own_language(memory):
    de = german(saved="Gespeichert: {title}", **GERMAN_DATES)
    parser = Parser(None, phrasebook=lambda _language: phrases_for("en"))  # it understands English, too
    assistant = Assistant(memory, parser, replies=lambda language: de if language == "de" else ENGLISH)
    said = "Remember that the spare key is under the blue pot."
    assert assistant.handle(said, "kitchen", SPOKEN, language="de").text.startswith("Gespeichert: ")
    assert assistant.handle(said, "office", SPOKEN, language="en").text.startswith("Saved: ")
