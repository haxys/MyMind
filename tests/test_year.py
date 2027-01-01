"""The simulated year: its answers must be true of its notes, or a score on it means nothing."""

from datetime import date

import pytest

from conftest import FakeLlm
from mymind.core.markdown import parse_card
from mymind.eval import run_answers, run_eval
from mymind.testdata.year import generate_year, load_year_queries

QUERIES = load_year_queries()["queries"]


@pytest.fixture(scope="module")
def year(tmp_path_factory):
    dest = tmp_path_factory.mktemp("year") / "vault"
    generate_year(dest)
    return dest


@pytest.fixture(scope="module")
def notes(year):
    """Every note by its key."""
    cards = [parse_card(p.read_text(encoding="utf-8")) for p in (year / "cards").glob("*.md")]
    return {str(c.meta["id"]).removeprefix("test-"): c for c in cards}


def asked(q):
    return next(item for item in QUERIES if item["q"] == q)


def text(card):
    return f"{card.title} {card.summary} {card.meta['occurred']} {card.meta.get('places')}".lower()


def said_on(card):
    return date.fromisoformat(str(card.meta["created"])[:10])


def test_the_year_is_455_notes_said_within_it(notes):
    assert len(notes) == 455
    assert all(date(2025, 11, 1) <= said_on(c) <= date(2026, 12, 19) for c in notes.values())


def test_the_year_is_the_same_every_time(year, tmp_path):
    generate_year(tmp_path / "again")
    first, again = ({p.relative_to(d): p.read_bytes() for p in d.rglob("*.md")} for d in (year, tmp_path / "again"))
    assert first == again


def test_a_fifth_of_the_notes_have_no_tags(notes):
    assert sum(not c.meta.get("tags") for c in notes.values()) == 455 // 5


def test_there_are_91_questions_and_their_notes_are_there(notes):
    assert len({item["q"] for item in QUERIES}) == 91
    assert {key for item in QUERIES for key in item["expect"]} <= set(notes)


def test_the_notes_expected_hold_the_answer(notes):
    for item in QUERIES:
        held = " ".join(text(notes[k]) for k in item["expect"])
        for words in item.get("says_all", [item["says"]] if "says" in item else []):
            assert any(w.lower() in held for w in words), (item["q"], words)


def test_a_note_that_is_out_of_date_doesnt_hold_the_answer(notes):
    changed = [item for item in QUERIES if item.get("kind") == "changed"]
    assert len(changed) == 10
    for item in changed:
        (key,) = item["expect"]
        old = notes[f"old-{key}"]
        assert said_on(old) < said_on(notes[key])
        assert not any(w.lower() in text(old) for w in item.get("says", [])), item["q"]


def test_counts_leave_out_what_only_nearly_counts():
    assert asked("How many times did I go climbing with Theo this year?")["count"] == 14
    assert asked("How many times have I been climbing this year?")["count"] == 19
    assert asked("How many times have I been climbing since September?")["count"] == 6


def test_the_last_time_is_given_as_a_day_however_its_said():
    joan = asked("When did I last speak to Aunt Joan?")
    assert joan["kind"] == "latest"
    assert joan["expect"] == ["joan-letters"]
    assert {"August 9", "9 August", "9th of August"} <= set(joan["says"])


def test_promises_not_kept_yet_are_due_after_today(notes):
    (still_to_do,) = [i for i in QUERIES if i["q"] == "What have I said I'd do and not done yet?"]
    due = [date.fromisoformat(str(notes[k].meta["occurred"])) for k in still_to_do["expect"]]
    assert len(due) == 5
    assert min(due) > date(2026, 12, 19)


def test_the_year_can_be_searched_with_its_questions(year):
    report = run_eval(year, load_year_queries())
    assert len(report.results) == 91


def test_an_existing_folder_is_left_alone(year):
    with pytest.raises(FileExistsError):
        generate_year(year)


@pytest.mark.parametrize(
    ("q", "answer", "right"),
    [
        ("How many vitamin D tablets should I take?", "One a day, but it was low, so I now take two.", True),
        ("How many vitamin D tablets should I take?", "I take one vitamin D tablet a day.", False),
        ("Do I like olives?", "I didn't on February 27th, but I started to like them on June 19th.", True),
        ("Do I like olives?", "I don't like olives.", False),
    ],
)
def test_an_answer_that_says_how_it_changed_is_right(year, q, answer, right):
    llm = FakeLlm(reply={"found": True, "answer": answer, "sources": [1]})
    (result,) = run_answers(year, {"now": "2026-12-19", "queries": [asked(q)]}, llm).results
    assert result.right is right


def test_every_promise_says_whether_it_was_done_and_the_open_ones_are_all_read_out(year):
    queries = {"now": load_year_queries()["now"], "queries": [asked("What have I said I'd do and not done yet?")]}
    (result,) = run_answers(year, queries, FakeLlm(asked={"asks": "open_tasks", "event": "", "when": None})).results
    assert result.right, result.reply
    assert not result.extra
    assert "5 things" in result.reply
