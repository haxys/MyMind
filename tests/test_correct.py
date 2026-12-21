"""Keeping a card's summary in step with its transcript wherever it's edited."""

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
