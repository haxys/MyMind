"""Two edits of one note at the same time are both kept, unless they change the same part."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from mymind.core.card import EntityKind
from mymind.core.markdown import parse_card
from mymind.core.merging import ClashError, merge

BASE = "---\ntype: person\npeople: ['[[Bob]]']\n---\n# Alice\n\nA friend.\n\nWorks at the bakery.\n"
ANSWERED = BASE.replace("'[[Bob]]'", "'[[Bob]]', '[[Zoe]]'") + "\n## Interview\n\n### How did you meet?\n\nAt school.\n"


def test_an_edit_to_the_text_and_an_answer_are_both_kept():
    merged = merge(BASE, BASE.replace("A friend.", "An old friend."), ANSWERED)
    assert merged == ANSWERED.replace("A friend.", "An old friend.")


def test_what_both_add_at_the_end_is_kept_yours_first():
    merged = merge(BASE, BASE + "\nLikes tea.\n", ANSWERED)
    assert merged.index("Likes tea.") < merged.index("## Interview")
    assert "At school." in merged


def test_a_list_gets_what_each_added_and_loses_what_you_took_off():
    yours = BASE.replace("'[[Bob]]'", "'[[Ana]]'").replace("type: person", "type: person\nme: true")
    meta = parse_card(merge(BASE, yours, ANSWERED)).meta
    assert meta == {"type": "person", "me": True, "people": ["[[Zoe]]", "[[Ana]]"]}


def test_the_same_change_made_twice_is_made_once():
    theirs = BASE.replace("bakery", "library")
    yours = theirs.replace("A friend.", "An old friend.")
    assert merge(BASE, yours, theirs) == yours


@pytest.mark.parametrize(
    ("yours", "theirs"),
    [("bakery", "library"), ("type: person", "type: place"), ("A friend.\n\nWorks at the bakery.\n", "")],
)
def test_changes_to_the_same_part_clash(yours, theirs):
    with pytest.raises(ClashError):
        merge(BASE, BASE.replace(yours, "something else"), BASE.replace("bakery", "library").replace(yours, theirs))


def test_changes_made_at_the_same_moment_are_all_kept(empty_memory):
    rel = empty_memory.add_entity(EntityKind.PERSON, "Alice")

    def add(n):
        empty_memory.edit_card(rel, lambda card: replace(card, summary=f"{card.summary}\nline {n}."), f"edit {n}")

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(add, range(40)))
    text = empty_memory.vault.read(rel)
    assert all(f"line {n}." in text for n in range(40))
