"""Correcting by voice, and keeping a card's summary in step with its transcript wherever it's edited."""

from datetime import datetime, timedelta, timezone

import pytest

from mymind.assistant import Assistant
from mymind.core.markdown import parse_card
from mymind.core.service import MemoryService
from mymind.nlu.parser import Parser
from mymind.nlu.phrasebook import phrases_for
from mymind.testdata.seed import FRIEND, NEIGHBOR

SPOKEN = datetime(2026, 12, 19, 10, 0, tzinfo=timezone(timedelta(hours=-5)))


@pytest.fixture
def memory(vault, tmp_path):
    m = MemoryService(vault, tmp_path / "s", commit_quiet_s=60, summarize=phrases_for("en").summary_of)
    m.scan()
    yield m
    m.close()


@pytest.fixture
def mymind(memory):
    a = Assistant(memory, Parser(None))
    return lambda text: a.handle(text, device="air", spoken_at=SPOKEN)


def card_at(memory, rel):
    return parse_card(memory.vault.read(rel))


def backlink_paths(memory, title):
    page = memory.index.resolve(title)[0]
    return {memory.index.get(b["id"]).path for b in memory.index.backlinks(page.id)}


# ---------------------------------------------------------------- by voice
def test_call_it_renames_the_card_just_saved(memory, mymind):
    rel = mymind("Remember that we got lost in the old town.").card
    assert mymind("No, call it Lost in Alfama.").text == "Renamed: Lost in Alfama."
    assert card_at(memory, rel).title == "Lost in Alfama"
    mymind("Undo.")
    assert card_at(memory, rel).title != "Lost in Alfama"


def test_a_misheard_name_is_fixed_everywhere_on_the_card(memory, mymind):
    rel = mymind(f"Remember that {FRIEND} lent me her ladder.").card
    assert f"[[{FRIEND}]]" in memory.vault.read(rel)
    reply = mymind(f"No, that was {NEIGHBOR}, not {FRIEND}.")
    assert reply.text == f"Fixed: {NEIGHBOR}, not {FRIEND}."
    card = card_at(memory, rel)
    assert f"{NEIGHBOR} lent me her ladder" in card.raw
    assert NEIGHBOR in card.summary
    assert card.meta["people"] == [f"[[{NEIGHBOR}]]"]
    assert rel in backlink_paths(memory, NEIGHBOR)
    assert rel not in backlink_paths(memory, FRIEND)


def test_fixing_to_a_new_name_offers_a_page(memory, mymind):
    mymind(f"Remember that {FRIEND} lent me her ladder.")
    assert mymind(f"That was Bob, not {FRIEND}.").text.endswith("Bob is new. Create a page for them?")


def test_a_fix_for_a_word_the_card_doesnt_have_changes_nothing(memory, mymind):
    rel = mymind(f"Remember that {FRIEND} lent me her ladder.").card
    before = memory.vault.read(rel)
    assert "doesn't say Monday" in mymind("It was Tuesday, not Monday.").text
    assert memory.vault.read(rel) == before


def test_corrections_need_a_card(mymind):
    assert "first" in mymind("Call it Paella night.").text
    assert "first" in mymind(f"That was {NEIGHBOR}, not {FRIEND}.").text


# ---------------------------------------------------------------- edits made elsewhere
def _edit(memory, rel, old, new):
    text = memory.vault.read(rel)
    memory.vault.write(rel, text.replace(old, new))
    memory.on_file_changed(memory.vault.abs(rel))


def test_fixing_the_transcript_elsewhere_rewrites_a_summary_you_never_touched(memory, mymind):
    rel = mymind(f"Remember that {FRIEND} lent me her ladder.").card
    _edit(memory, rel, f"> Remember that {FRIEND} lent", f"> Remember that {NEIGHBOR} lent")
    card = card_at(memory, rel)
    assert card.summary == f"{NEIGHBOR} lent me her ladder."
    assert memory.find(f"{NEIGHBOR} ladder")[0].note.path == rel


def test_a_summary_you_edited_is_never_overwritten(memory, mymind):
    rel = mymind(f"Remember that {FRIEND} lent me her ladder.").card
    _edit(memory, rel, "\nAnnabel lent me her ladder.\n", "\nBorrowed the tall ladder.\n")  # the summary line
    _edit(memory, rel, f"> Remember that {FRIEND} lent", f"> Remember that {NEIGHBOR} lent")
    assert card_at(memory, rel).summary == "Borrowed the tall ladder."
    assert memory.is_stale(rel)


def test_cards_from_before_this_are_left_alone(memory):
    rel = memory.find("paella")[0].note.path
    before = memory.vault.read(rel)
    _edit(memory, rel, "Rafael cooked paella", "Rafa cooked paella")
    assert card_at(memory, rel).summary == parse_card(before).summary
    assert not memory.is_stale(rel)


def test_a_voice_fix_doesnt_make_your_own_summary_overwritable(memory, mymind):
    rel = mymind(f"Remember that {FRIEND} lent me her ladder.").card
    _edit(memory, rel, "\nAnnabel lent me her ladder.\n", "\nAnnabel's tall ladder, borrowed.\n")
    mymind(f"That was {NEIGHBOR}, not {FRIEND}.")
    _edit(memory, rel, f"{NEIGHBOR} lent me", f"{NEIGHBOR} lent us")
    assert card_at(memory, rel).summary == f"{NEIGHBOR}'s tall ladder, borrowed."
