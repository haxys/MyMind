"""A change the model read into unusual words is made only after a yes (design §8.1)."""

from datetime import datetime, timedelta, timezone

import pytest

from conftest import FakeLlm
from mymind.assistant import Assistant
from mymind.core.service import MemoryService
from mymind.nlu.parser import Parser

SPOKEN = datetime(2026, 12, 19, 10, 0, tzinfo=timezone(timedelta(hours=-5)))
KEY = "Remember that the spare key is under the blue pot."
ODD = "Scrap what I did a moment ago"  # no phrase knows it: only the model can read it


@pytest.fixture
def memory(vault, tmp_path):
    m = MemoryService(vault, tmp_path / "s", commit_quiet_s=60)
    m.scan()
    yield m
    m.close()


@pytest.fixture
def llm():
    return FakeLlm({})


@pytest.fixture
def mymind(memory, llm):
    a = Assistant(memory, Parser(llm))

    def say(text, device="air"):
        return a.handle(text, device=device, spoken_at=SPOKEN)

    return say


def test_an_undo_the_model_guessed_is_asked_about_first(memory, mymind, llm):
    saved = mymind(KEY).card
    llm.answer = {"intent": "undo"}
    reply = mymind(ODD)
    assert reply.asks
    assert reply.text.startswith("Undo ")
    assert memory.vault.abs(saved).exists()
    assert mymind("yes").text.startswith("Undone")
    assert not memory.vault.abs(saved).exists()


def test_no_leaves_it_as_it_was(memory, mymind, llm):
    saved = mymind(KEY).card
    llm.answer = {"intent": "undo"}
    mymind(ODD)
    assert not mymind("no").asks
    assert memory.vault.abs(saved).exists()


def test_saying_something_else_drops_the_guess(memory, mymind, llm):
    saved = mymind(KEY).card
    llm.answer = {"intent": "undo"}
    mymind(ODD)
    mymind("Open Rafael.")
    mymind("yes")
    assert memory.vault.abs(saved).exists()


def test_a_guessed_take_back_names_what_it_would_take_back(memory, mymind, llm):
    saved = mymind(KEY).card
    llm.answer = {"intent": "wrong"}
    reply = mymind(ODD)
    assert reply.asks
    assert "spare key" in reply.text.lower()
    assert mymind("yes").text.startswith("OK, I took that back")
    assert not memory.vault.abs(saved).exists()


def test_a_guessed_rename_is_asked_about_first(memory, mymind, llm):
    saved = mymind(KEY).card
    llm.answer = {"intent": "rename", "new_title": "Key spot"}
    said = "Key spot is a better name for it"
    reply = mymind(said)
    assert reply.asks
    assert "Key spot" in reply.text
    assert "Key spot" not in memory.vault.read(saved)
    mymind("yes")
    assert "# Key spot" in memory.vault.read(saved)


def test_a_guessed_fix_is_asked_about_first(memory, mymind, llm):
    saved = mymind(KEY).card
    llm.answer = {"intent": "fix", "wrong": "blue", "right": "green"}
    reply = mymind("swap blue for green there")
    assert reply.asks
    assert "blue pot" in memory.vault.read(saved)
    mymind("yes")
    assert "green pot" in memory.vault.read(saved)


def test_a_phrase_still_acts_at_once(memory, mymind, llm):
    saved = mymind(KEY).card
    llm.answer = {"intent": "other"}
    assert mymind("Undo.").text.startswith("Undone")
    assert not memory.vault.abs(saved).exists()


def test_a_guessed_undo_with_nothing_to_undo_says_so(mymind, llm):
    llm.answer = {"intent": "undo"}
    reply = mymind(ODD)
    assert not reply.asks
    assert "nothing" in reply.text.lower()
