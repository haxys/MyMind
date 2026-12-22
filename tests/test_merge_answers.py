"""`mymind merge-answers`: old interview answers move onto the cards they're about."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from mymind.cli import main
from mymind.core.card import CardDraft, EntityKind, Link
from mymind.core.service import MemoryService

NOW = datetime(2026, 12, 19, 10, 0, tzinfo=UTC)


@pytest.fixture
def state(tmp_path):
    main(["--state", str(tmp_path / "s"), "init", "--vault", str(tmp_path / "vault")])
    return tmp_path / "s"


@pytest.fixture
def vault(state):
    return state.parent / "vault"


@pytest.fixture
def memory(state, vault):
    m = MemoryService(vault, state)
    m.scan()
    yield m
    m.close()


def answer(memory, title, question, words, minutes=0, **details):
    draft = CardDraft(title, words, words, extra=f"## Question\n\n{question}", **details)
    return memory.remember(draft, created=NOW + timedelta(minutes=minutes))[1]


def files(vault):
    return {p.relative_to(vault).as_posix(): p.read_text() for p in vault.rglob("*.md")}


def merge(state, *flags):
    return main(["--state", str(state), "merge-answers", *flags])


def test_answers_move_onto_their_cards_and_one_undo_brings_them_back(memory, state, vault):
    alice = memory.add_entity(EntityKind.PERSON, "Alice")
    heron = memory.remember(CardDraft("Saw a heron", "Saw a heron."))[1]
    answer(memory, "Met on an app", "How did you meet Alice?", "On a dating app.", people=["Bob", "Alice"])
    answer(memory, "First walk", "What came next?", "A walk.", 1, people=["Alice"])
    answer(memory, "By the canal", "Where was it?", "By the canal.", 2, links=[Link("Saw a heron", "Saw a heron")])
    before = files(vault)

    assert merge(state) == 0
    assert files(vault) == before  # only a preview

    assert merge(state, "--apply") == 0
    after = files(vault)
    assert set(after) == {alice, heron}
    assert after[alice].index("On a dating app.") < after[alice].index("A walk.")
    assert "[[Bob]]" in after[alice]
    assert "2026-12-19" in after[alice]
    assert "By the canal." in after[heron]

    assert merge(state, "--undo") == 0
    assert files(vault) == before


def test_an_answer_about_an_answer_goes_where_that_one_went(memory, state, vault):
    alice = memory.add_entity(EntityKind.PERSON, "Alice")
    answer(memory, "Met on an app", "How did you meet Alice?", "On a dating app.", people=["Alice"])
    answer(memory, "It was funny", "How did it feel?", "Funny.", 1, links=[Link("Met on an app", "Met on an app")])
    merge(state, "--apply")
    after = files(vault)
    assert set(after) == {alice}
    assert "Funny." in after[alice]


def test_someone_with_no_page_gets_one(memory, state, vault):
    answer(memory, "Met on an app", "How did you meet Alice?", "On a dating app.", people=["Alice"])
    merge(state, "--apply")
    assert "On a dating app." in files(vault)["people/Alice.md"]


def test_what_cant_be_moved_safely_is_left_alone(memory, state, vault, capsys):
    unclear = answer(memory, "Dinner", "Who came?", "Both of them.", people=["Alice", "Bob"])
    linked = answer(memory, "Met on an app", "How did you meet Alice?", "On a dating app.", 1, people=["Alice"])
    memory.remember(CardDraft("Anniversary", "Three years.", links=[Link("Met on an app")]))
    grown = answer(memory, "A walk", "What did Alice say?", "Hello.", 2, people=["Alice"])
    memory.edit_card(grown, lambda c: replace(c, extra=f"{c.extra}\n\n## More\n\nMine."), "edit")
    before = files(vault)
    merge(state, "--apply")
    assert files(vault) == before
    said = capsys.readouterr().out
    assert {unclear, linked, grown} <= set(before)
    assert "Anniversary links to it" in said


def test_your_rewritten_summary_is_what_moves(memory, state, vault):
    rel = answer(memory, "Met on an app", "How did you meet Alice?", "On a dating ap.", people=["Alice"])
    memory.edit_card(rel, lambda c: replace(c, summary="On a dating app, in May."), "edit")
    merge(state, "--apply")
    assert "On a dating app, in May." in files(vault)["people/Alice.md"]


def test_undo_with_nothing_merged_says_so(memory, state):
    assert merge(state, "--undo") == 1
