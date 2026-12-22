"""Every section of a card counts: it is searched, read to answer, and kept when the card changes."""

from datetime import UTC, datetime

import pytest

from conftest import FakeEmbedder, FakeLlm
from mymind.answering import Answers
from mymind.core.card import CardDraft, EntityKind
from mymind.core.markdown import parse_card, render_card
from mymind.core.passages import excerpt, passages
from mymind.core.service import MemoryService
from mymind.recall import Searcher

NOW = datetime(2026, 12, 19, 10, 0, tzinfo=UTC)
FILLER = "Nothing much to say about this part of it, really, but here it is all the same. " * 12


@pytest.fixture
def memory(tmp_path):
    (tmp_path / "vault").mkdir()
    m = MemoryService(tmp_path / "vault", tmp_path / "s", history=False)
    m.scan()
    yield m
    m.close()


def written(memory, body, rel="cards/house.md"):
    memory.write_note(rel, f"---\ntype: fact\n---\n# The house\n\n{body}\n", None)


def test_words_under_any_heading_are_found(memory):
    written(memory, "Bought in spring.\n\n## Kitchen\n\nThe tiles are terracotta.\n\n### Oven\n\nRuns hot.")
    assert [r.note.title for r in memory.find("terracotta")] == ["The house"]
    assert [r.note.title for r in memory.find("oven runs hot")] == ["The house"]


def test_a_section_is_found_by_meaning_however_much_else_is_on_the_card(memory):
    memory.use_embedder(FakeEmbedder())
    written(memory, f"{FILLER}\n\n## Attic\n\n{FILLER * 3}\n\n## Pets\n\nPuppy")
    memory.embed_missing()
    hits = Searcher(memory, min_similarity=0.5).ask("house greyhound", None, NOW)
    assert [h.note.title for h in hits if h.meaning_rank] == ["The house"]


def test_the_model_reads_the_section_that_bears_on_the_question(memory):
    rooms = "\n\n".join(f"## Room {i}\n\n{FILLER}" for i in range(4))
    written(memory, f"{FILLER}\n\n{rooms}\n\n## Boiler\n\nThe boiler code is E4.")
    llm = FakeLlm(reply={"found": True, "answer": "It's E4.", "sources": [1]})
    assert Answers(Searcher(memory), llm).answer("What's the boiler code?", NOW).text == "It's E4."
    assert "The boiler code is E4." in llm.asked[-1]


def test_without_a_model_the_section_that_answers_is_read_out(memory):
    memory.add_entity(EntityKind.PERSON, "Alice")
    rel = memory.index.resolve("Alice")[0].path
    memory.edit_card(rel, lambda c: c.with_answer("Where does Alice work?", "At the bakery.", "2026-12-18"), "answer")
    assert Answers(Searcher(memory), None).answer("Where does Alice work?", NOW).text == "At the bakery."


def test_a_page_with_answers_on_it_ranks_with_the_cards(memory):
    memory.add_entity(EntityKind.PERSON, "Alice")
    rel = memory.index.resolve("Alice")[0].path
    memory.edit_card(rel, lambda c: c.with_answer("Where does Alice work?", "At the bakery.", "2026-12-18"), "answer")
    for i in range(6):
        memory.remember(CardDraft(f"Walk {i}", f"{FILLER} Off work early.", people=["Alice"]))
    assert Searcher(memory).ask("Where does Alice work?", None, NOW)[0].note.path == rel


def test_adding_an_answer_keeps_everything_you_wrote():
    text = (
        "---\ntype: person\naliases: [Al]\n---\n# Alice\n\nA friend.\n\n## Interview\n\n### Old?\n\nYes.\n\n"
        "## Food\n\n- noodles\n\n## Links\n- [[Bob]]: her brother\n- https://example.com\n"
    )
    card = parse_card(text).with_answer("Where?", "Here.\n# not a heading", "2026-12-18", {"people": ["Al", "Bob"]})
    again = parse_card(render_card(card))
    assert again.summary == "A friend."
    assert [ln.target for ln in again.links] == ["Bob"]
    assert again.meta["people"] == ["[[Bob]]"]  # not herself
    rendered = render_card(again)
    assert "https://example.com" in rendered
    assert "- noodles" in rendered
    assert rendered.index("Yes.") < rendered.index("### Where?") < rendered.index("Here.") < rendered.index("## Food")


def test_passages_keep_their_headings_and_every_word():
    text = f"Opening.\n\n## Trip\n\n### Food\n\nPizza.\n\n### Empty\n\n## Last\n\n{'word ' * 100}"
    pieces = passages(text, 200)
    assert pieces[:3] == ["Opening.", "## Trip\n### Food\nPizza.", "## Trip\n### Empty"]
    assert sum(p.count("word") for p in pieces) == 100
    assert all(p.startswith("## Last") for p in pieces[3:])


def test_an_excerpt_fits_and_a_short_text_is_whole():
    assert excerpt("Short.", "anything", 100) == "Short."
    assert len(excerpt(FILLER * 5, "nothing alike", 300)) <= 300
