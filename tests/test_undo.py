"""Undo by voice says what it takes back in plain words, and each change has a history entry of its own."""

from datetime import datetime

import pytest

from mymind.assistant import Assistant
from mymind.core.card import CardDraft, EntityKind, Link
from mymind.core.undo import KINDS, Refusal
from mymind.nlu.parser import Parser
from mymind.saying import replies_for


@pytest.fixture
def lunch(memory):
    return memory.remember(CardDraft("Lunch", "Soup.", device="laptop"))[1]


def undo(memory):
    return Assistant(memory, Parser(None)).handle("undo", "laptop", datetime.now().astimezone()).text


def retitled(memory, rel, title):
    return memory.save(rel, f"---\ntype: person\n---\n# {title}\n", f"edit: {rel}", "laptop")


CHANGES = {
    "saving Lunch": lambda m, rel: None,
    "the edit to Lunch": lambda m, rel: m.save(rel, m.vault.read(rel) + "\nBread.\n", f"edit: {rel}", "laptop"),
    "making a page for Zanele": lambda m, rel: m.add_entity(EntityKind.PERSON, "Zanele", "laptop"),
    "renaming Zanele to Zanele Dube": lambda m, rel: retitled(
        m, m.add_entity(EntityKind.PERSON, "Zanele", "laptop"), "Zanele Dube"
    ),
    "linking Lunch to Soup": lambda m, rel: m.add_link(rel, Link("Soup"), "link: Lunch -> Soup [laptop]"),
    "deleting Lunch": lambda m, rel: m.delete(rel, f"delete: {rel} [laptop]"),
}


@pytest.mark.parametrize("what", CHANGES)
def test_undo_says_what_it_took_back(memory, lunch, what):
    CHANGES[what](memory, lunch)
    assert undo(memory) == f"Undone: {what}."


def test_undo_with_nothing_to_undo_says_so(memory):
    assert undo(memory) == replies_for("en")("undo_nothing")


def test_there_are_words_for_every_kind_of_change_and_every_refusal():
    say = replies_for("en")
    assert all(say(f"change_{kind}", of="this", to="that") for kind in KINDS)
    assert all(say(why) for why in Refusal)


def test_a_change_never_takes_someone_elses_edit_into_its_history_entry(memory, lunch):
    other = memory.vault.write("cards/Other.md", "# Other\n")
    memory.edit_card(lunch, lambda card: card, "edit: nothing [laptop]")
    memory.add_entity(EntityKind.PERSON, "Zanele", "laptop")
    assert memory.history.log(1)[0].paths == ["people/Zanele.md"]
    assert other.exists()


def test_an_outside_edit_survives_undoing_a_change_made_right_after_it(memory, lunch):
    path = memory.vault.abs(lunch)
    path.write_text(path.read_text(encoding="utf-8").replace("Soup.", "Tomato soup."), encoding="utf-8")
    memory.on_file_changed(path)
    memory.add_link(lunch, Link("Soup"), "link: Lunch -> Soup [laptop]")
    undo(memory)
    text = path.read_text(encoding="utf-8")
    assert "Tomato soup." in text
    assert "[[Soup]]" not in text


def test_edits_made_while_mymind_was_off_get_their_own_history_entry(memory, lunch):
    path = memory.vault.abs(lunch)
    path.write_text("# Lunch\n\nBread, and a longer text.\n", encoding="utf-8")
    memory.scan()
    memory.stop_watching()
    assert memory.history.log(1)[0].message.startswith("external edit:")
