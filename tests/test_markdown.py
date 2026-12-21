import pytest

from mymind.core.card import Card, CardDraft, EntityKind, EntityRef, Link, LinkKind
from mymind.core.markdown import parse_card, render_card, unlink
from mymind.core.naming import safe_filename, slugify
from mymind.testdata.seed import FRIEND


def test_render_then_parse_roundtrip():
    card = Card(
        meta={"id": "x1", "type": "event", "people": [f"[[{FRIEND}]]"], "tags": ["movie"]},
        title="Watched *Arrival*",
        summary="Summary line.",
        raw="The other day I watched Arrival.\nSecond line.",
        links=[Link("Lost in Alfama", "reminded me")],
    )
    parsed = parse_card(render_card(card))
    assert parsed == card
    assert parsed.entity_refs() == [EntityRef(EntityKind.PERSON, FRIEND)]


def test_tolerant_parsing_of_hand_written_notes():
    text = (
        "# My note\r\n\r\nSee [[Lisbon|the city]] and [[Kyoto#Temples]].\r\n\r\n## Links\r\n"
        "- [[Alfama]] — got lost there\r\n* [[Bare]]\r\n- not a link\r\n"
    )
    card = parse_card(text, fallback_title="file")
    assert card.title == "My note"
    assert card.meta == {}
    assert set(card.links) == {
        Link("Alfama", "got lost there"),
        Link("Bare"),
        Link("Lisbon", None, LinkKind.MENTION),
        Link("Kyoto", None, LinkKind.MENTION),
    }


def test_bad_frontmatter_does_not_crash():
    card = parse_card("---\n: : bad yaml [\n---\n# T\nbody", fallback_title="f")
    assert card.title == "T"
    assert card.meta == {}


def test_headings_inside_code_fences_are_text():
    card = parse_card("# Title\n\n```\n## not a section\n```\n")
    assert "## not a section" in card.summary


def test_draft_becomes_card_with_wikilinked_entities():
    draft = CardDraft("Lunch", people=["Elena"], tags=["food"], device="air")
    card = draft.to_card("id1", "2026-12-19T12:00:00")
    assert card.meta["people"] == ["[[Elena]]"]
    assert card.meta["places"] is None
    assert card.entity_refs() == [EntityRef(EntityKind.PERSON, "Elena")]


def test_filenames_are_portable():
    assert safe_filename('What: a "test"? <yes>/no') == "What a test yesno"
    assert safe_filename("...") == "untitled"
    assert slugify("Pastéis de nata at Manteigaria!") == "pasteis-de-nata-at-manteigaria"


def test_sections_of_your_own_survive_a_rewrite():
    text = (
        "---\nid: x\ntype: event\n---\n# Lost in Alfama\n\nGot lost.\n\n"
        "## My Notes\nThe tram was the 28.\n\n### Later\nWent back in 2025.\n\n"
        "## Links\n- [[Lisbon]]: same trip\n\n## Raw capture\n> We got lost.\n"
    )
    card = parse_card(text)
    again = parse_card(render_card(card))
    assert "## My Notes\nThe tram was the 28." in render_card(card)
    assert "### Later\nWent back in 2025." in render_card(card)
    assert (again.title, again.summary, again.raw, again.links) == (card.title, card.summary, card.raw, card.links)


@pytest.mark.parametrize(
    ("text", "plain"),
    [
        ("Watched Dune with [[Alice]] and [[Bob]].", "Watched Dune with Alice and Bob."),
        ("Lunch with [[Charlie Brown|Charlie]].", "Lunch with Charlie."),  # the text shown, not the page
        ("See [[Lisbon#Food]] for more.", "See Lisbon for more."),
        ("No links here.", "No links here."),
    ],
)
def test_wikilinks_become_plain_words(text, plain):
    assert unlink(text) == plain
