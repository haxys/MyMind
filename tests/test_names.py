"""Matching names heard in speech to the people, places and projects already in the vault."""

import pytest

from mymind.core.card import CardDraft, EntityKind
from mymind.core.service import MemoryService
from mymind.nlu.names import GUESS_SCORE, Match, NameResolver, names_in, similarity
from mymind.testdata.seed import FRIEND, MISHEARD, NEIGHBOR, NICKNAME


@pytest.fixture
def resolver(vault, tmp_path):
    memory = MemoryService(vault, tmp_path / "s", history=False)
    memory.scan()
    yield NameResolver(memory.index), memory
    memory.close()


@pytest.mark.parametrize(
    ("heard", "kind", "name"),
    [
        (FRIEND, EntityKind.PERSON, FRIEND),
        (FRIEND.lower(), EntityKind.PERSON, FRIEND),
        (NICKNAME, EntityKind.PERSON, FRIEND),  # an alias
        (NEIGHBOR, EntityKind.PERSON, NEIGHBOR),  # sounds like the nickname, but is someone else
        ("Summit", EntityKind.PLACE, "Summit Climbing Gym"),
        ("Lisbon", EntityKind.PERSON, "Lisbon"),  # the model guessed the wrong kind: the vault knows better
    ],
)
def test_known_names(resolver, heard, kind, name):
    r, _ = resolver
    m = r.resolve(heard, kind)
    assert m.status == Match.KNOWN
    assert m.name == name


def test_the_vault_decides_the_kind(resolver):
    r, _ = resolver
    assert r.resolve("Lisbon", EntityKind.PERSON).kind == EntityKind.PLACE


def test_a_close_mishearing_is_offered_as_a_guess(resolver):
    r, _ = resolver
    m = r.resolve(MISHEARD, EntityKind.PERSON)
    assert m.status == Match.MAYBE
    assert m.name == FRIEND


@pytest.mark.parametrize("heard", ["Zanele", "Al"])  # unknown; and too short to guess from
def test_new_names(resolver, heard):
    r, _ = resolver
    m = r.resolve(heard, EntityKind.PERSON)
    assert m.status == Match.NEW
    assert m.name == heard


def test_a_name_already_used_on_a_card_is_known_even_without_a_page(resolver):
    r, memory = resolver
    memory.remember(CardDraft("Lunch with Zanele", people=["Zanele"]))
    m = r.resolve("zanele", EntityKind.PERSON)
    assert m.status == Match.KNOWN
    assert m.name == "Zanele"
    assert not m.has_page


# Each pair is below the guessing score as spelled: only the sound rules bring them together.
@pytest.mark.parametrize(("heard", "known"), [("kristy", "christy"), ("filipa", "philippa")])
def test_names_spelled_differently_for_the_same_sound_are_close(heard, known):
    assert similarity(heard, known) >= GUESS_SCORE


def pages(memory, *names):
    for name in names:
        memory.add_entity(EntityKind.PERSON, name)


def test_a_first_name_means_the_only_person_who_has_it(resolver):
    r, memory = resolver
    pages(memory, "Zanele Moyo")
    m = r.resolve("zanele", EntityKind.PERSON)
    assert (m.status, m.name) == (Match.KNOWN, "Zanele Moyo")


def test_a_first_name_several_people_have_is_asked_about(resolver):
    r, memory = resolver
    pages(memory, "Zanele Moyo", "Zanele Dube", "Zanele")
    m = r.resolve("Zanele", EntityKind.PERSON)
    assert (m.status, m.name, m.others) == (Match.MAYBE, "Zanele", ("Zanele Dube", "Zanele Moyo"))
    assert r.resolve("Zanele Dube", EntityKind.PERSON).status == Match.KNOWN  # a full name never is


def test_a_question_with_a_full_name_is_not_about_a_namesake(resolver):
    _, memory = resolver
    pages(memory, "Zanele", "Zanele Moyo", "Zanele Dube")
    entities = memory.index.entities()
    assert names_in("What did Zanele Dube say?", entities) == (("Zanele Dube",), ())
    assert set(names_in("What did Zanele say?", entities)[0]) == {"Zanele", "Zanele Moyo", "Zanele Dube"}
