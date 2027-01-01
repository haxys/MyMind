"""Finding the card a question is about: keywords and meaning together, narrowed by names and time."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from conftest import FakeEmbedder, wait_for
from mymind.core.card import CardDraft, EntityKind
from mymind.core.service import MemoryService
from mymind.recall import Searcher
from mymind.testdata.seed import FRIEND, NEIGHBOR

MIN = 0.2  # the fake embedder's similarities run lower than a real model's
NOW = datetime(2026, 12, 19, 10, 0, tzinfo=timezone(timedelta(hours=-5)))


@pytest.fixture
def memory(tmp_path):
    m = MemoryService(tmp_path / "vault", tmp_path / "state", history=False, embedder=FakeEmbedder())
    for name in (FRIEND, NEIGHBOR):
        m.add_entity(EntityKind.PERSON, name)
    m.add_entity(EntityKind.PLACE, "Lisbon")
    yield m
    m.close()


def card(memory, title, summary, occurred, *, people=(), places=()):
    draft = CardDraft(title=title, summary=summary, occurred=occurred, people=list(people), places=list(places))
    _, rel = memory.remember(draft)
    return rel


def titles(hits):
    return [h.note.title for h in hits]


def ask(memory, question, when=None, **kw):
    memory.embed_missing()
    return Searcher(memory, **{"min_similarity": MIN, **kw}).ask(question, when, NOW)


def test_a_card_is_found_by_meaning_not_only_by_its_words(memory):
    card(memory, "Saw Arrival", "Saw the film Arrival at the Roxie.", "2026-12-16")
    card(memory, "Fixed the gate", "Fixed the garden gate.", "2026-12-15")
    assert titles(ask(memory, "Which movie did I watch?")) == ["Saw Arrival"]


def test_a_name_in_the_question_narrows_to_that_persons_cards(memory):
    card(memory, f"Arrival with {FRIEND}", "Watched Arrival.", "2026-12-16", people=[FRIEND])
    card(memory, f"Dune with {NEIGHBOR}", "Watched Dune.", "2026-12-01", people=[NEIGHBOR])
    assert titles(ask(memory, f"What movie did I see with {NEIGHBOR}?"))[0] == f"Dune with {NEIGHBOR}"
    assert titles(ask(memory, f"What movie did I see with {FRIEND}?"))[0] == f"Arrival with {FRIEND}"


def test_a_place_in_the_question_lists_what_happened_there(memory):
    card(memory, "Lost in Alfama", "Got lost in the alleys.", "2023-05-02", places=["Lisbon"])
    card(memory, "Pastéis de nata", "Best custard tarts.", "2023-05-03", places=["Lisbon"])
    card(memory, "Bike ride", "Rode to the coast.", "2026-12-10")
    assert set(titles(ask(memory, "What happened in Lisbon?"))) == {"Lost in Alfama", "Pastéis de nata"}


def test_a_place_mentioned_in_passing_does_not_hide_the_answer(memory):
    card(memory, "Garage code", "The garage behind the Lisbon flat opens with 9025.", "2026-12-01")
    card(memory, "Pastéis de nata", "Best custard tarts.", "2023-05-03", places=["Lisbon"])
    assert titles(ask(memory, "What's the garage code behind the flat in Lisbon?")) == ["Garage code"]


def test_what_happened_somewhere_else_is_not_the_answer_for_a_place(memory):
    card(memory, "Dinner in Porto", "Ate grilled sardines for dinner.", "2023-05-06")
    assert ask(memory, "What did I eat for dinner in Lisbon?", min_similarity=1.0) == []


def test_what_a_place_was_already_searched_for_is_not_brought_back_by_its_name(memory):
    """Kyoto's temple isn't its museum, and naming Kyoto makes it no closer."""
    memory.add_entity(EntityKind.PLACE, "Kyoto")
    card(memory, "Kyoto", "Kyoto temple.", "2024-04-08", places=["Kyoto"])
    assert ask(memory, "Which museum was it in Kyoto?") == []


def test_another_places_cards_are_not_the_answer_for_a_place(memory):
    memory.add_entity(EntityKind.PLACE, "Porto")
    card(memory, "Tile museum", "Visited the tile museum.", "2023-05-06", places=["Porto"])
    assert ask(memory, "Which museum did we visit in Lisbon?") == []


def test_a_place_in_passing_never_brings_someone_elses_cards(memory):
    card(memory, "Paella", f"{FRIEND} cooked paella.", "2026-11-26", people=[FRIEND])
    assert ask(memory, f"Did {NEIGHBOR} cook paella in Lisbon?") == []


def test_a_time_phrase_prefers_cards_from_then(memory):
    card(memory, "Watched Arrival", f"Watched Arrival with {FRIEND}.", "2026-12-16", people=[FRIEND])
    card(memory, "Watched Contact", f"Watched Contact with {FRIEND}.", "2026-06-01", people=[FRIEND])
    hits = ask(memory, f"The other day I watched a movie with {FRIEND}. What was it?", "the other day")
    assert titles(hits)[0] == "Watched Arrival"


def test_a_wrong_time_phrase_does_not_hide_the_answer(memory):
    card(memory, "Watched Contact", f"Watched Contact with {FRIEND}.", "2026-06-01", people=[FRIEND])
    assert titles(ask(memory, f"What movie did I watch with {FRIEND} yesterday?", "yesterday")) == ["Watched Contact"]


def test_nothing_related_finds_nothing(memory):
    card(memory, "Watched Arrival", f"Watched Arrival with {FRIEND}.", "2026-12-16", people=[FRIEND])
    assert ask(memory, "What's my passport number?") == []


def test_pages_for_people_and_places_are_not_answers(memory):
    card(memory, "Watched Arrival", f"Watched Arrival with {FRIEND}.", "2026-12-16", people=[FRIEND])
    assert FRIEND not in titles(ask(memory, FRIEND))


def page(memory, name, text):
    rel = memory.add_entity(EntityKind.PERSON, name)
    memory.write_note(rel, memory.vault.read(rel).rstrip("\n") + f"\n\n{text}\n", f"edit {name}")


def test_what_you_write_on_a_persons_page_is_found(memory):
    card(memory, "Watched Arrival", f"Watched Arrival with {FRIEND}.", "2026-12-16", people=[FRIEND])
    page(memory, FRIEND, "We got together in June 2015, at Maya's barbecue.")
    assert titles(ask(memory, f"When did I get together with {FRIEND}?"))[0] == FRIEND


def test_a_card_comes_before_a_page_that_only_shares_a_word(memory):
    card(memory, "Sam recommended Piranesi", "Sam recommended the book Piranesi.", "2026-11-02", people=["Sam"])
    page(memory, "Sam", "Friend from the book club.")
    assert titles(ask(memory, "What book did Sam recommend?")) == ["Sam recommended Piranesi", "Sam"]


def test_a_persons_page_is_found_by_meaning(memory):
    page(memory, FRIEND, "My partner. We started dating in June 2015.")
    card(memory, "Fixed the gate", "Fixed the garden gate.", "2026-12-15")
    assert FRIEND in titles(ask(memory, "Who is my partner?"))


def test_without_the_embedding_model_keywords_still_work(tmp_path):
    m = MemoryService(tmp_path / "v", tmp_path / "s", history=False, embedder=FakeEmbedder(error=True))
    try:
        card(m, "Saw Arrival", "Saw the film Arrival.", "2026-12-16")
        assert titles(ask(m, "When did I see Arrival?")) == ["Saw Arrival"]
        assert ask(m, "Which movie did I watch?") == []  # needs meaning: not found, and not guessed
    finally:
        m.close()


def test_a_new_card_is_found_by_meaning_without_waiting_for_a_reindex(memory):
    card(memory, "Saw Arrival", "Saw the film Arrival.", "2026-12-16")
    searcher = Searcher(memory, MIN)
    assert wait_for(lambda: titles(searcher.ask("Which movie did I watch?", None, NOW)) == ["Saw Arrival"])


def test_an_edited_card_is_found_by_its_new_meaning(memory):
    rel = card(memory, "Evening", "Fixed the garden gate.", "2026-12-16")
    memory.embed_missing()
    memory.edit_card(rel, lambda c: replace(c, summary="Saw a film."), "edit")
    searcher = Searcher(memory, MIN)
    assert wait_for(lambda: titles(searcher.ask("Which movie did I watch?", None, NOW)) == ["Evening"])


def test_changing_the_embedding_model_re_embeds_every_card(tmp_path):
    first = MemoryService(tmp_path / "v", tmp_path / "s", history=False, embedder=FakeEmbedder("one"))
    card(first, "A", "Saw a film.", "2026-12-16")
    card(first, "B", "Fixed the gate.", "2026-12-16")
    first.embed_missing()
    first.close()
    second = MemoryService(tmp_path / "v", tmp_path / "s", history=False, embedder=FakeEmbedder("two"))
    try:
        assert second.embed_missing() == 2
        assert second.embed_missing() == 0
    finally:
        second.close()


def test_one_shared_word_is_not_an_answer(memory):
    card(memory, "Elena's salary advice", "Name a number at the top of the range.", "2026-11-02")
    keywords_only = {"min_similarity": 1.0}  # the fake embedder sees "number" in both, as a real one would not
    assert ask(memory, "What's my passport number?", **keywords_only) == []
    assert titles(ask(memory, "What did Elena say about my salary?", **keywords_only)) == ["Elena's salary advice"]


def test_a_time_phrase_alone_lists_what_happened_then(memory):
    card(memory, "Fed the cat", "Fed the neighbour's cat.", "2026-12-18")
    card(memory, "Bike ride", "Rode to the coast.", "2026-12-10")
    assert titles(ask(memory, "What did I do yesterday?", "yesterday")) == ["Fed the cat"]


def test_with_a_name_an_everyday_verb_alone_is_not_an_answer(memory):
    card(memory, f"{FRIEND}'s knee", f"{FRIEND} said the surgery went well.", "2026-12-01", people=[FRIEND])
    keywords_only = {"min_similarity": 1.0}
    assert ask(memory, f"What did {FRIEND} say about my haircut?", **keywords_only) == []
    assert titles(ask(memory, f"What did {FRIEND} say about her surgery?", **keywords_only)) == [f"{FRIEND}'s knee"]


def test_a_name_in_the_question_is_not_what_its_meaning_is_compared_on(memory):
    card(memory, f"{NEIGHBOR}'s new job", f"{NEIGHBOR} started at the bike shop.", "2026-11-01", people=[NEIGHBOR])
    card(memory, f"Dune with {NEIGHBOR}", "Watched Dune.", "2026-12-01", people=[NEIGHBOR])
    assert ask(memory, f"What did {NEIGHBOR} cook for Thanksgiving?") == []  # her cards share only her name
    assert titles(ask(memory, f"What did {NEIGHBOR} and I watch?")) == [f"Dune with {NEIGHBOR}"]


def test_nothing_about_the_named_person_is_not_answered_with_someone_elses_card(memory):
    card(memory, "Rafael's paella", "Rafael cooked paella for Thanksgiving.", "2026-11-26")
    card(memory, f"{NEIGHBOR}'s new job", f"{NEIGHBOR} started at the bike shop.", "2026-11-01", people=[NEIGHBOR])
    assert ask(memory, f"What did {NEIGHBOR} cook for Thanksgiving?") == []


def test_every_card_found_has_a_similarity_even_if_found_by_keywords(memory):
    card(memory, "Saw Arrival", "Saw the film Arrival.", "2026-12-16")
    card(memory, "Arrival lounge", "Waited in the arrival lounge.", "2026-12-10")
    hits = ask(memory, "When did I see Arrival?", min_similarity=0.99)  # too strict to find anything by meaning
    assert titles(hits)
    assert all(h.similarity is not None for h in hits)


@pytest.mark.parametrize(
    "asked", ["What do I think about {}?", "What do you think of {}?", "How do I feel about {}?", "Do I like {}?"]
)
def test_asking_what_you_think_of_someone_finds_their_page_then_their_cards(memory, asked):
    card(memory, f"Lunch with {FRIEND}", "Had soup.", "2026-12-10", people=[FRIEND])
    card(memory, f"Lunch with {NEIGHBOR}", "Had pie.", "2026-12-11", people=[NEIGHBOR])
    page(memory, FRIEND, "The kindest person I know.")
    assert titles(ask(memory, asked.format(FRIEND))) == [FRIEND, f"Lunch with {FRIEND}"]


def test_a_card_that_says_what_you_think_comes_before_later_ones_that_dont(memory):
    card(memory, f"{FRIEND} on stage", f"I think {FRIEND} is wonderful.", "2026-01-10", people=[FRIEND])
    card(memory, f"Lunch with {FRIEND}", "Had soup.", "2026-12-10", people=[FRIEND])
    assert titles(ask(memory, f"What do I think about {FRIEND}?"))[0] == f"{FRIEND} on stage"


@pytest.mark.parametrize(
    "asked",
    [
        "List every film I've watched.",
        "Show me all the films I've watched.",
        "Can you name all of the films I've watched?",
        "What are all the films I've watched?",
    ],
)
def test_words_that_only_ask_for_a_list_are_not_searched_for(memory, asked):
    card(memory, "Arrival", "Watched the film Arrival.", "2026-12-16")
    card(memory, "Every chore", "All the chores on the list: name, show, every one.", "2026-12-17")
    assert titles(ask(memory, asked, min_similarity=1.0)) == ["Arrival"]  # by keywords alone


def test_a_list_you_wrote_down_is_still_found_by_that_word(memory):
    card(memory, "Shopping list", "Eggs and flour.", "2026-12-16")
    assert titles(ask(memory, "What's on my shopping list?", min_similarity=1.0)) == ["Shopping list"]


def test_everything_about_somewhere_lists_what_happened_there(memory):
    card(memory, "Lost in Alfama", "Got lost in the alleys.", "2023-05-02", places=["Lisbon"])
    card(memory, "Bike ride", "Rode to the coast.", "2026-12-10")
    assert titles(ask(memory, "List everything about Lisbon.")) == ["Lost in Alfama"]


class Placed:
    """An embedding model that puts each card, by its title, at a set similarity to every question."""

    name = "placed"

    def __init__(self, **similarity):
        self.similarity = similarity

    def embed(self, texts, *, query=False):
        def vector(text):
            sim = 1.0 if query else next((s for t, s in self.similarity.items() if text.startswith(t)), 0.0)
            return [sim, (1 - sim**2) ** 0.5]

        return [vector(t) for t in texts]


@pytest.fixture
def placed(tmp_path):
    made = []

    def make(**similarity):
        m = MemoryService(tmp_path / "pv", tmp_path / "ps", history=False, embedder=Placed(**similarity))
        made.append(m)
        return m

    yield make
    for m in made:
        m.close()


def test_a_card_ranks_above_a_page_that_matches_as_well(placed):
    memory = placed(Arrival=0.7)
    card(memory, "Arrival", "At the Roxie.", "2026-12-16")  # best by meaning
    page(memory, FRIEND, "## Interview\n\nLoves a good film, always has watched them.")  # best by keywords
    assert titles(ask(memory, "Which film have I watched?", min_similarity=0.6)) == ["Arrival", FRIEND]


def test_a_card_just_under_the_cutoff_is_found_when_a_close_one_is_over_it(placed):
    memory = placed(Arrival=0.63, Contact=0.58, Gate=0.5)
    for title in ("Arrival", "Contact", "Gate"):
        card(memory, title, "Noted.", "2026-12-16")
    assert titles(ask(memory, "Which film have I watched?", min_similarity=0.6)) == ["Arrival", "Contact"]


def test_a_card_just_under_the_cutoff_is_not_found_beside_a_far_better_one(placed):
    memory = placed(Arrival=0.85, Contact=0.58)
    for title in ("Arrival", "Contact"):
        card(memory, title, "Noted.", "2026-12-16")
    assert titles(ask(memory, "Which film have I watched?", min_similarity=0.6)) == ["Arrival"]


def test_cards_all_under_the_cutoff_are_not_found(placed):
    memory = placed(Arrival=0.59, Contact=0.58)
    for title in ("Arrival", "Contact"):
        card(memory, title, "Noted.", "2026-12-16")
    assert ask(memory, "Which film have I watched?", min_similarity=0.6) == []


def test_every_card_with_the_words_is_found_however_many(memory):
    swims = {f"Swim {n}" for n in range(30)}
    for title in swims:
        card(memory, title, "Swam across the lake.", "2026-12-10")
    assert set(titles(ask(memory, "When did I swim in the lake?", min_similarity=1.0))) == swims


def test_every_card_close_enough_in_meaning_is_found_however_many(placed):
    swims = [f"Swim{n:02d}" for n in range(30)]
    memory = placed(**dict.fromkeys(swims, 0.7), Gate=0.5)
    for title in (*swims, "Gate"):
        card(memory, title, "Noted.", "2026-12-16")
    assert set(titles(ask(memory, "Which film have I watched?", min_similarity=0.6))) == set(swims)


def test_a_card_over_the_cutoff_is_not_found_beside_a_far_better_one(placed):
    memory = placed(Arrival=0.75, Contact=0.7, Gate=0.55)
    for title in ("Arrival", "Contact", "Gate"):
        card(memory, title, "Noted.", "2026-12-16")
    assert titles(ask(memory, "Which film have I watched?", min_similarity=0.5)) == ["Arrival", "Contact"]


def test_a_far_card_with_the_questions_words_is_still_found(placed):
    memory = placed(Arrival=0.75, Gate=0.55)
    card(memory, "Arrival", "Noted.", "2026-12-16")
    card(memory, "Gate", "Watched a film about a gate.", "2026-12-16")
    found = titles(ask(memory, "Which film have I watched?", min_similarity=0.5))
    assert set(found) == {"Arrival", "Gate"}
