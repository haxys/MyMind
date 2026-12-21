""" "That reminds me" and undo, by voice: what you hear, and what ends up in the vault. Browsing, linking and
editing are the web UI's (design §8.2): voice keeps nothing you can't see."""

from datetime import datetime, timedelta, timezone

import pytest

from mymind.assistant import Assistant
from mymind.core.service import MemoryService
from mymind.nlu.parser import Parser

SPOKEN = datetime(2026, 12, 19, 10, 0, tzinfo=timezone(timedelta(hours=-5)))


@pytest.fixture
def memory(vault, tmp_path):
    m = MemoryService(vault, tmp_path / "s", commit_quiet_s=60)
    m.scan()
    yield m
    m.close()


@pytest.fixture
def mymind(memory):
    a = Assistant(memory, Parser(None))

    def say(text, device="air"):
        return a.handle(text, device=device, spoken_at=SPOKEN)

    return say


def path_of(memory, title):
    return next(n.path for n in memory.index.resolve(title))


def read(memory, title):
    return memory.vault.read(path_of(memory, title))


# ---------------------------------------------------------------- linking
def test_that_reminds_me_saves_a_card_and_offers_to_link_it_to_what_was_just_said(memory, mymind):
    assert mymind("Who made paella?").card == path_of(memory, "Rafael's paella")
    reply = mymind("That reminds me of cooking over a fire at the lake.")
    assert reply.text.startswith("Saved:")
    assert reply.text.endswith("Link it to Rafael's paella as 'reminded me'?")
    new = reply.card
    assert mymind("yes").text.startswith("Linked")
    assert "- [[Rafael's paella]]: reminded me" in memory.vault.read(new)
    paella = memory.index.id_for_path(path_of(memory, "Rafael's paella"))
    assert new in {memory.index.get(b["id"]).path for b in memory.index.backlinks(paella)}


def test_no_keeps_the_card_without_the_link(memory, mymind):
    mymind("Who made paella?")
    new = mymind("That reminds me of cooking over a fire at the lake.").card
    mymind("no")
    assert "[[Rafael's paella]]" not in memory.vault.read(new)


def test_that_reminds_me_with_nothing_open_just_saves(memory, mymind):
    reply = mymind("That reminds me of cooking over a fire at the lake.")
    assert reply.text.startswith("Saved:")
    assert "Link it" not in reply.text


# ---------------------------------------------------------------- undo
def test_undo_takes_back_what_you_just_saved(memory, mymind):
    saved = mymind("Remember that the spare key is under the blue pot.").card
    reply = mymind("Undo.")
    assert reply.text.startswith("Undone")
    assert not memory.vault.abs(saved).exists()
    assert saved not in {h.note.path for h in memory.find("spare key blue pot")}


def test_undoing_a_change_that_isnt_fresh_says_what_it_is_and_asks_first(memory):
    a = Assistant(memory, Parser(None))
    now = datetime.now().astimezone()
    saved = a.handle("Remember that the spare key is under the blue pot.", device="air", spoken_at=now).card
    reply = a.handle("Undo.", device="air", spoken_at=now + timedelta(hours=9))  # the next morning
    assert reply.asks
    assert "spare key" in reply.text.lower()
    assert memory.vault.abs(saved).exists()
    assert a.handle("yes", device="air", spoken_at=now + timedelta(hours=9)).text.startswith("Undone")
    assert not memory.vault.abs(saved).exists()


def test_a_fresh_change_is_undone_at_once(memory):
    a = Assistant(memory, Parser(None))
    now = datetime.now().astimezone()
    saved = a.handle("Remember that the spare key is under the blue pot.", device="air", spoken_at=now).card
    assert a.handle("Undo.", device="air", spoken_at=now + timedelta(minutes=2)).text.startswith("Undone")
    assert not memory.vault.abs(saved).exists()


def test_undo_goes_back_one_step_at_a_time(memory, mymind):
    first = mymind("Remember that the spare key is under the blue pot.").card
    second = mymind("Remember that the bike lock code is 4512.").card
    mymind("Undo.")
    assert memory.vault.abs(first).exists()
    assert not memory.vault.abs(second).exists()
    mymind("Undo.")
    assert not memory.vault.abs(first).exists()


def test_undo_takes_back_a_link(memory, mymind):
    mymind("Who made paella?")
    new = mymind("That reminds me of cooking over a fire at the lake.").card
    mymind("yes")
    mymind("Undo.")
    assert "[[Rafael's paella]]" not in memory.vault.read(new)
    assert memory.vault.abs(new).exists()


def test_undo_only_takes_back_your_own_devices_changes(memory, mymind):
    saved = mymind("Remember that the spare key is under the blue pot.").card
    assert "nothing" in mymind("Undo.", device="phone").text.lower()
    assert memory.vault.abs(saved).exists()


def test_undo_wont_overwrite_a_change_made_since(memory, mymind):
    saved = mymind("Remember that the spare key is under the blue pot.").card
    edited = memory.vault.read(saved) + "\nMoved it to the shed.\n"
    memory.vault.write(saved, edited)
    reply = mymind("Undo.")
    assert "changed since" in reply.text
    assert memory.vault.read(saved) == edited


# ---------------------------------------------------------------- "that's wrong" is undo
@pytest.mark.parametrize("said", ["That's wrong.", "No, that's not right.", "That is incorrect"])
def test_thats_wrong_is_undo(memory, mymind, said):
    saved = mymind("Remember that the spare key is under the blue pot.").card
    reply = mymind(said)
    assert reply.text.startswith("Undone:")
    assert not memory.vault.abs(saved).exists()


@pytest.mark.parametrize(
    "said",
    ["Open Rafael.", "Follow Rafael.", "Back.", "Link this to Rafael.", "Call it Paella night.",
     "That was Rafa, not Rafael.", "Add a person named Zanele."],
)  # fmt: skip
def test_browsing_and_editing_are_not_voice_commands(memory, mymind, said):
    before = {n.path: memory.vault.read(n.path) for n in memory.index.recent(limit=500)}
    reply = mymind(said)
    assert not reply.asks
    assert {n.path: memory.vault.read(n.path) for n in memory.index.recent(limit=500)} == before
