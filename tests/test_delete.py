"""Deleting a card or a page, by voice: it always asks first, and "undo" brings it back."""

from datetime import datetime, timedelta, timezone

import pytest

from conftest import FakeLlm
from mymind.assistant import Assistant
from mymind.core.service import MemoryService
from mymind.nlu.parser import Parser
from mymind.testdata.seed import FRIEND

SPOKEN = datetime(2026, 12, 19, 10, 0, tzinfo=timezone(timedelta(hours=-5)))
KEY = "Remember that the spare key is under the blue pot."


@pytest.fixture
def memory(vault, tmp_path):
    m = MemoryService(vault, tmp_path / "s", commit_quiet_s=60)
    m.scan()
    yield m
    m.close()


@pytest.fixture
def llm():
    return FakeLlm({"intent": "other"})


@pytest.fixture
def mymind(memory, llm):
    a = Assistant(memory, Parser(llm))

    def say(text, device="air"):
        return a.handle(text, device=device, spoken_at=SPOKEN)

    return say


def path_of(memory, title):
    return next(n.path for n in memory.index.resolve(title))


def gone(memory, rel):
    return not memory.vault.abs(rel).exists() and memory.index.id_for_path(rel) is None


# ---------------------------------------------------------------- the memory service
def test_a_deleted_note_leaves_the_vault_the_index_and_search(memory):
    rel = path_of(memory, "Rafael's paella")
    memory.delete(rel, "delete: Rafael's paella [air]")
    assert gone(memory, rel)
    assert rel not in {h.note.path for h in memory.find("paella")}
    assert memory.history.log(1)[0].message == "delete: Rafael's paella [air]"


def test_a_deletion_is_undone_like_any_other_change(memory):
    rel = path_of(memory, "Rafael's paella")
    before = memory.vault.read(rel)
    memory.delete(rel, "delete: Rafael's paella [air]")
    assert memory.undo("air") == "delete: Rafael's paella"
    assert memory.vault.read(rel) == before
    assert rel in {h.note.path for h in memory.find("paella")}


# ---------------------------------------------------------------- by voice, by name only (design §8.2)
PAELLA = "Rafael's paella"


@pytest.mark.parametrize("said", ["Delete this.", "delete that card", "Remove it.", "Erase this note please"])
def test_delete_this_asks_for_a_name_and_deletes_nothing(memory, mymind, said):
    saved = mymind(KEY).card
    reply = mymind(said)
    assert not reply.asks
    assert "undo" in reply.text.lower()
    assert memory.vault.abs(saved).exists()


def test_a_note_can_be_deleted_by_name(memory, mymind):
    rel = path_of(memory, PAELLA)
    reply = mymind(f"Delete {PAELLA}.")
    assert reply.asks
    assert reply.text == f"Delete {PAELLA}?"
    assert memory.vault.abs(rel).exists()  # nothing happens before the yes
    assert mymind("yes").text.startswith("Deleted")
    assert gone(memory, rel)


def test_no_keeps_it(memory, mymind):
    rel = path_of(memory, PAELLA)
    mymind(f"Delete {PAELLA}.")
    assert mymind("no").text == "OK, I kept it."
    assert memory.vault.abs(rel).exists()


def test_saying_something_else_keeps_it(memory, mymind):
    rel = path_of(memory, PAELLA)
    mymind(f"Delete {PAELLA}.")
    mymind("Who made paella?")
    mymind("yes")
    assert memory.vault.abs(rel).exists()


def test_deleting_a_page_says_which_cards_still_name_it(memory, mymind):
    rel = path_of(memory, FRIEND)
    reply = mymind(f"Delete {FRIEND}'s page.")
    assert reply.text.startswith(f"Delete the page for {FRIEND}?")
    assert "cards mention" in reply.text
    mymind("yes")
    assert gone(memory, rel)
    assert memory.find(FRIEND)  # the cards that name them stay


def test_undo_brings_a_deleted_card_back(memory, mymind):
    rel = path_of(memory, PAELLA)
    mymind(f"Delete {PAELLA}.")
    mymind("yes")
    assert mymind("Undo.").text.startswith("Undone")
    assert memory.vault.abs(rel).exists()


def test_a_name_that_matches_nothing_says_so(mymind):
    reply = mymind("Delete the zebra spreadsheet.")
    assert "couldn't find" in reply.text
    assert not reply.asks


def test_a_delete_the_model_heard_is_asked_about_too(memory, mymind, llm):
    rel = path_of(memory, PAELLA)
    llm.answer = {"intent": "delete", "target": PAELLA}
    reply = mymind(f"Get rid of {PAELLA} for good")
    assert reply.asks
    mymind("yes")
    assert gone(memory, rel)


def test_a_delete_the_model_heard_without_a_name_deletes_nothing(memory, mymind, llm):
    saved = mymind(KEY).card
    llm.answer = {"intent": "delete", "target": None}
    assert not mymind("Get rid of that one for good").asks
    assert memory.vault.abs(saved).exists()


def test_forget_it_is_not_a_delete(memory, mymind):
    saved = mymind(KEY).card
    assert not mymind("Forget it.").text.startswith("Delete")
    assert memory.vault.abs(saved).exists()
