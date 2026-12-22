"""Changing a page's title: every link to it still leads there, and reads as it did."""

import pytest

from mymind.core.card import CardDraft, EntityKind, Link
from mymind.core.markdown import parse_card, split_frontmatter
from mymind.core.renaming import TitleTakenError
from mymind.core.service import MemoryService

PAGE, RENAMED = "people/Alice.md", "people/Alice Reyes.md"


@pytest.fixture
def memory(tmp_path):
    m = MemoryService(tmp_path / "vault", tmp_path / "state", commit_quiet_s=60)
    yield m
    m.close()


@pytest.fixture
def alice(memory):
    memory.add_entity(EntityKind.PERSON, "Alice")
    return memory


def note(memory, text, name="Lunch", front="type: event"):
    rel = f"cards/{name}.md"
    memory.write_note(rel, f"---\n{front}\n---\n# {name}\n\n{text}\n", None)
    return rel


def retitle(memory, rel, old, new, device="kitchen"):
    return memory.save(rel, memory.vault.read(rel).replace(f"# {old}\n", f"# {new}\n"), f"edit: {rel}", device)


def body(memory, rel):
    return split_frontmatter(memory.vault.read(rel))[1].split("\n\n", 1)[1].strip()


def leads_to(memory, rel):
    return {link.path for link in memory.links(memory.vault.read(rel))}


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("Ate with [[Alice]].", "Ate with [[Alice Reyes|Alice]]."),
        ("See [[Alice|this example]].", "See [[Alice Reyes|this example]]."),
        ("[[alice]] again", "[[Alice Reyes|alice]] again"),
        ("[[Alice#Work]]", "[[Alice Reyes#Work|Alice]]"),
        ("[[Alice#Work|her job]]", "[[Alice Reyes#Work|her job]]"),
        ("[[Alice Smith]] and Alice", "[[Alice Smith]] and Alice"),
        ("## Links\n- [[Alice|her]]: old friend\n- [[Alice]]", "## Links\n- [[Alice Reyes|her]]: old friend\n"
         "- [[Alice Reyes|Alice]]"),
    ],
)  # fmt: skip
def test_links_get_the_new_title_and_keep_the_words_they_showed(alice, before, after):
    rel = note(alice, before)
    assert retitle(alice, PAGE, "Alice", "Alice Reyes") == RENAMED
    assert body(alice, rel) == after


def test_the_page_moves_to_its_new_name_and_stays_the_same_note(alice):
    note_id = alice.index.id_for_path(PAGE)
    retitle(alice, PAGE, "Alice", "Alice Reyes")
    assert not alice.vault.abs(PAGE).exists()
    assert alice.index.id_for_path(RENAMED) == note_id
    assert not alice.index.resolve("Alice")  # free for someone new


def test_people_listed_on_a_card_follow_with_or_without_brackets(alice):
    listed = note(alice, "Hi.", front="people: ['[[Alice]]', Bob]")
    plain = note(alice, "Hi.", "Supper", front="people: Alice\nhost: '[[Alice]]'")
    retitle(alice, PAGE, "Alice", "Alice O'Neil")
    assert parse_card(alice.vault.read(listed)).meta["people"] == ["[[Alice O'Neil|Alice]]", "Bob"]
    assert parse_card(alice.vault.read(plain)).meta["host"] == "[[Alice O'Neil|Alice]]"
    assert "people/Alice O'Neil.md" in leads_to(alice, listed) & leads_to(alice, plain)


def test_a_page_whose_file_never_had_its_name_keeps_its_links_too(memory):
    me = memory.about_me("Me")
    me = retitle(memory, me, "Me", "Alice")
    rel = note(memory, "[[Alice]] and [[Me|I]]")
    me = retitle(memory, me, "Alice", "Alice Reyes")
    assert me == RENAMED
    assert memory.index.me()[0].title == "Alice Reyes"
    assert body(memory, rel) == "[[Alice Reyes|Alice]] and [[Me|I]]"  # "Me" was already nobody's


def test_saving_a_page_whose_file_doesnt_match_its_title_renames_the_file(memory):
    memory.write_note("people/Me.md", "---\ntype: person\nme: true\n---\n# Alice\n", None)
    rel = note(memory, "[[Alice]], or [[Me]]")
    assert memory.save("people/Me.md", memory.vault.read("people/Me.md"), "edit", "kitchen") == PAGE
    assert memory.about_me("Me") == PAGE  # still yours
    assert body(memory, rel) == "[[Alice]], or [[Alice|Me]]"


def test_an_edit_is_saved_where_it_is_if_another_page_has_the_file_its_title_needs(alice):
    alice.write_note("people/Me.md", "# Alice\n", None)
    assert alice.save("people/Me.md", "# Alice\n\nLikes tea.\n", "edit", "kitchen") == "people/Me.md"
    assert "Likes tea." in alice.vault.read("people/Me.md")


def test_renaming_it_back_leaves_plain_links(alice):
    rel = note(alice, "Ate with [[Alice]].")
    retitle(alice, PAGE, "Alice", "Alice Reyes")
    retitle(alice, RENAMED, "Alice Reyes", "Alice")
    assert body(alice, rel) == "Ate with [[Alice]]."


def test_a_name_also_used_by_a_place_follows_only_where_the_person_is_meant(memory):
    memory.add_entity(EntityKind.PERSON, "Jordan")
    memory.add_entity(EntityKind.PLACE, "Jordan")
    rel = note(memory, "[[Jordan]]", front="people: ['[[Jordan]]']\nplaces: ['[[Jordan]]']")
    retitle(memory, "people/Jordan.md", "Jordan", "Jordan Lee")
    card = parse_card(memory.vault.read(rel))
    assert (card.meta["people"], card.meta["places"]) == (["[[Jordan Lee|Jordan]]"], ["[[Jordan]]"])
    assert body(memory, rel) == "[[Jordan]]"  # could have been either


def test_a_title_another_page_has_is_refused_and_nothing_changes(alice):
    alice.add_entity(EntityKind.PERSON, "Alice Reyes")
    rel = note(alice, "[[Alice]]")
    with pytest.raises(TitleTakenError):
        retitle(alice, PAGE, "Alice", "Alice Reyes")
    assert leads_to(alice, rel) == {PAGE}


def test_a_title_a_link_cant_hold_still_keeps_its_links(alice):
    rel = note(alice, "[[Alice]]")
    to = retitle(alice, PAGE, "Alice", "Alice [work]")
    assert leads_to(alice, rel) == {to}


def test_a_card_can_be_renamed_too_and_links_in_the_page_itself_follow(memory):
    _, rel = memory.remember(CardDraft("Paella", "Good. See [[Paella]]."))
    _, other = memory.remember(CardDraft("Supper", "Rice.", links=[Link("Paella", "same dish")]))
    assert retitle(memory, rel, "Paella", "Seafood paella") == rel  # named for its date: the file stays
    assert leads_to(memory, other) == {rel}
    assert "[[Seafood paella|Paella]]: same dish" in memory.vault.read(other)
    assert "See [[Seafood paella|Paella]]." in memory.vault.read(rel)


def test_a_summary_still_counts_as_made_from_its_transcript(alice):
    _, rel = alice.remember(CardDraft("Lunch", "Ate with [[Alice]].", raw="I ate with [[Alice]]."))
    retitle(alice, PAGE, "Alice", "Alice Reyes")
    card = parse_card(alice.vault.read(rel))
    assert card.raw == "I ate with [[Alice Reyes|Alice]]."
    assert card.summary_state() == "current"
    assert card.summary_is_generated()


@pytest.mark.parametrize("new", ["Alice Reyes", "Zoe"])
def test_one_undo_takes_back_the_title_the_file_and_the_links(alice, new):
    rel = note(alice, "Ate with [[Alice]].")
    note_id = alice.index.id_for_path(PAGE)
    to = retitle(alice, PAGE, "Alice", new)
    alice.undo("kitchen")
    assert body(alice, rel) == "Ate with [[Alice]]."
    assert not alice.vault.abs(to).exists()
    assert alice.index.id_for_path(PAGE) == note_id


def test_a_renamed_pages_history_goes_back_to_before_and_a_namesakes_starts_anew(alice):
    alice.save(PAGE, alice.vault.read(PAGE) + "\nLikes tea.\n", f"edit: {PAGE}", "kitchen")
    retitle(alice, PAGE, "Alice", "Alice Reyes")
    versions = alice.history.log_of(RENAMED)
    assert [v.message.split(":")[0] for v in versions] == ["rename", "edit", "add person"]
    assert "Likes tea." in alice.history.read_of(versions[1].sha, RENAMED)
    alice.add_entity(EntityKind.PERSON, "Alice")
    assert len(alice.history.log_of(PAGE)) == 1


def test_history_survives_an_undone_rename(alice):
    retitle(alice, PAGE, "Alice", "Alice Reyes")
    alice.undo("kitchen")
    assert alice.history.log_of(PAGE)[-1].message.startswith("add person")


def test_a_title_changed_in_an_editor_takes_the_links_along(memory):
    me = retitle(memory, memory.about_me("Me"), "Me", "Alice")
    path = memory.vault.abs(me)
    rel = note(memory, "[[Alice]]")
    path.write_text(path.read_text(encoding="utf-8").replace("# Alice", "# Alice Reyes"), encoding="utf-8")
    memory.on_file_changed(path)
    assert path.exists()  # the editor has it open
    assert leads_to(memory, rel) == {me}
