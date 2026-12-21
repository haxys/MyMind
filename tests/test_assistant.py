"""Remembering and recalling, end to end: what you say, what it answers, and what ends up in the vault."""

from datetime import datetime, timedelta, timezone

import pytest

from conftest import FakeEmbedder, FakeLlm
from mymind.assistant import Assistant
from mymind.core.card import CardDraft
from mymind.core.markdown import parse_card
from mymind.core.service import MemoryService
from mymind.nlu.parser import Parser
from mymind.testdata.seed import COWORKER_NICKNAME, FRIEND, MISHEARD, NEIGHBOR

SPOKEN = datetime(2026, 12, 19, 10, 0, tzinfo=timezone(timedelta(hours=-5)))


@pytest.fixture
def memory(vault, tmp_path):
    m = MemoryService(vault, tmp_path / "s", commit_quiet_s=0.2)
    m.scan()
    yield m
    m.close()


def assistant(memory, **answer):
    llm = FakeLlm({"intent": "remember", "type": "event", "when": None, "places": [], "tags": [], **answer})
    return Assistant(memory, Parser(llm))


def say(a, text):
    return a.handle(text, device="air", spoken_at=SPOKEN).text


def card(memory, title):
    hit = next(h for h in memory.find(title) if h.note.title == title)
    return parse_card(memory.vault.read(hit.note.path)), hit.note


def test_remember_saves_a_card_and_says_so(memory):
    a = assistant(memory, title="Sam recommended Piranesi", type="recommendation", people=["Sam"])
    said = "Remember that Sam recommended the book Piranesi."
    assert say(a, said) == "Saved: Sam recommended Piranesi."
    c, row = card(memory, "Sam recommended Piranesi")
    assert c.meta["type"] == "recommendation"
    assert c.meta["people"] == ["[[Sam]]"]
    assert c.meta["device"] == "air"
    assert c.raw == said  # the transcript, word for word
    assert row.occurred == "2026-12-19"  # no time phrase: it happened when you said it
    assert memory.history.log(1)[0].message.startswith("remember: Sam recommended Piranesi")
    assert say(a, "yes") == "There's nothing to confirm."  # Sam is known: no questions


def test_the_time_phrase_sets_when_it_happened(memory):
    a = assistant(memory, title=f"Watched Arrival with {FRIEND}", people=[FRIEND], when="the other day")
    say(a, f"The other day I watched Arrival with {FRIEND}.")
    assert card(memory, f"Watched Arrival with {FRIEND}")[1].occurred == "2026-12-16"


def test_a_new_person_gets_a_page_if_you_say_yes(memory):
    a = assistant(memory, title="Coffee with Zanele", people=["Zanele"])
    reply = say(a, "Remember I had coffee with Zanele.")
    assert reply == "Saved: Coffee with Zanele. Zanele is new. Create a page for them?"
    assert say(a, "yes") == "Created a page for Zanele."
    page = memory.index.resolve("Zanele")
    assert [p.type for p in page] == ["person"]
    assert memory.history.log(1)[0].message.startswith("add person: Zanele")


def test_no_page_if_you_say_no_but_the_card_keeps_the_name(memory):
    a = assistant(memory, title="Coffee with Zanele", people=["Zanele"])
    say(a, "Remember I had coffee with Zanele.")
    assert say(a, "no") == "OK, no page."
    assert memory.index.resolve("Zanele") == []
    assert card(memory, "Coffee with Zanele")[0].meta["people"] == ["[[Zanele]]"]


@pytest.mark.parametrize("said", ["Yes, please.", "Yes, create a page for Zanele.", "Yeah, go ahead.", "Sure, thanks!"])
def test_a_yes_with_more_words_still_answers_the_question(memory, said):
    a = assistant(memory, title="Coffee with Zanele", people=["Zanele"])
    say(a, "Remember I had coffee with Zanele.")
    assert say(a, said) == "Created a page for Zanele."
    assert [p.type for p in memory.index.resolve("Zanele")] == ["person"]


@pytest.mark.parametrize("said", ["No, thanks.", "Nope, not now."])
def test_a_no_with_more_words_still_answers_the_question(memory, said):
    a = assistant(memory, title="Coffee with Zanele", people=["Zanele"])
    say(a, "Remember I had coffee with Zanele.")
    assert say(a, said) == "OK, no page."
    assert memory.index.resolve("Zanele") == []


def test_a_yes_with_more_words_is_not_an_answer_when_nothing_was_asked(memory):
    a = assistant(memory, title="Yes to the bake sale", people=[])
    assert say(a, "Yes, please, sign me up for the bake sale.") == "Saved: Yes to the bake sale."


def test_a_misheard_name_is_checked_and_fixed_on_the_card(memory):
    a = assistant(memory, title=f"Lunch with {MISHEARD}", people=[MISHEARD])
    assert say(a, f"Remember I had lunch with {MISHEARD}.") == f"Saved: Lunch with {MISHEARD}. Did you mean {FRIEND}?"
    assert say(a, "yes") == f"Fixed: {FRIEND}."
    c, _ = card(memory, f"Lunch with {MISHEARD}")
    assert c.meta["people"] == [f"[[{FRIEND}]]"]
    assert MISHEARD in c.raw  # the transcript is never changed for you


def test_if_it_was_not_the_guess_it_offers_a_new_page(memory):
    a = assistant(memory, title=f"Lunch with {MISHEARD}", people=[MISHEARD])
    say(a, f"Remember I had lunch with {MISHEARD}.")
    assert say(a, "no") == f"{MISHEARD} is new. Create a page for them?"
    assert say(a, "yes") == f"Created a page for {MISHEARD}."


def test_several_questions_come_one_at_a_time(memory):
    a = assistant(memory, title="Dinner", people=["Zanele", "Bongani"], places=["Nando's"])
    assert say(a, "Remember dinner with Zanele and Bongani at Nando's.").endswith(
        "Zanele is new. Create a page for them?"
    )
    assert say(a, "yes") == "Created a page for Zanele. Bongani is new. Create a page for them?"
    assert say(a, "no") == "OK, no page. Nando's is new. Create a page for it?"
    assert say(a, "yes") == "Created a page for Nando's."
    assert [p.type for p in memory.index.resolve("Nando's")] == ["place"]


def test_saying_something_else_drops_the_open_question(memory):
    a = assistant(memory, title="Coffee with Zanele", people=["Zanele"])
    say(a, "Remember I had coffee with Zanele.")
    a = assistant(memory, title="Spare key under the pot", people=[])
    assert say(a, "Remember the spare key is under the blue pot.") == "Saved: Spare key under the pot."
    assert say(a, "yes") == "There's nothing to confirm."


def test_each_device_has_its_own_questions(memory):
    a = assistant(memory, title="Coffee with Zanele", people=["Zanele"])
    say(a, "Remember I had coffee with Zanele.")
    assert a.handle("yes", device="desktop", spoken_at=SPOKEN).text == "There's nothing to confirm."
    assert say(a, "yes") == "Created a page for Zanele."


def test_without_a_model_it_still_saves_using_what_the_vault_knows(memory):
    a = Assistant(memory, Parser(None))
    reply = say(a, "Remember that yesterday I had coffee with Theo at Blue Door.")
    assert reply == "Saved: Yesterday I had coffee with Theo at Blue Door."
    c, row = card(memory, "Yesterday I had coffee with Theo at Blue Door")
    assert row.occurred == "2026-12-18"
    assert c.meta["people"] == ["[[Theo]]"]
    assert c.meta["places"] == ["[[Blue Door Café]]"]


def test_without_a_model_long_titles_are_shortened(memory):
    a = Assistant(memory, Parser(None))
    reply = say(a, "Remember the plumber said the water heater has maybe two years left before it fails.")
    assert reply == "Saved: The plumber said the water heater has maybe two years…"


def test_without_a_model_it_explains_how_to_save(memory):
    a = Assistant(memory, Parser(None))
    assert "remember" in say(a, "The other day I watched Arrival.").lower()


# ---------------------------------------------------------------- recall


@pytest.mark.parametrize(
    ("asked", "answer"),
    [
        (
            f"The other day I watched a movie with {FRIEND}. What was it?",
            "Thursday the 17th: Movie night at your place. Arrival's nonlinear time stuck with both of us.",
        ),
        (
            f"What movie did I see with {NEIGHBOR}?",
            f"October 4th: Dune Part Two at the IMAX with {NEIGHBOR}. The sandworm riding scene was unreal.",
        ),
        (
            "Where did we get lost in Lisbon?",
            f"May 14th, 2023: {FRIEND} and you got completely lost in the Alfama alleys and ended up at a tiny "
            "fado bar.",
        ),
    ],
)
def test_an_event_is_answered_with_when_it_happened_and_what_you_said(memory, asked, answer):
    reply = Assistant(memory, Parser(None)).handle(asked, device="air", spoken_at=SPOKEN)
    assert reply.text == answer
    assert reply.card is not None
    assert memory.vault.abs(reply.card).exists()


def test_a_fact_is_answered_in_your_own_words_not_the_title(memory):
    a = assistant(memory, title="My Loving Family", type="fact", people=["Ana", "Sam"])
    say(a, "Remember that my wife is Ana and my partner is Sam.")
    assert say(a, "Who is my wife?") == "Your wife is Ana and your partner is Sam."


def test_the_answer_says_only_what_you_said_not_what_the_model_added(memory):
    a = assistant(memory, title="Favorite color is blue", type="fact", people=[])
    say(a, "Remember that I like the colour blue.")
    assert say(a, "What colour do I like?") == "You like the colour blue."


def test_time_words_are_said_afresh_from_today(memory):
    a = assistant(memory, title="Fed the neighbour's cat", type="event", people=[], when="yesterday")
    say(a, "Yesterday I fed the neighbour's cat.")
    assert say(a, "When did I feed the neighbour's cat?") == "Yesterday: You fed the neighbour's cat."
    later = a.handle("When did I feed the neighbour's cat?", device="air", spoken_at=SPOKEN + timedelta(days=30))
    assert later.text == "December 18th, 2026: You fed the neighbour's cat."  # asked in the new year


def test_asking_when_gives_the_date_even_for_a_fact(memory):
    a = assistant(memory, title="Boiler code", type="fact", people=[])
    say(a, "Remember that the boiler error code was E4.")
    assert say(a, "When did the boiler show error E4?") == "Today: The boiler error code was E4."


def test_a_long_note_is_cut_to_its_first_sentences(memory):
    a = assistant(memory, title="Trip notes", type="thought", people=[])
    say(a, "Remember that Porto was lovely. The wine was great. The hills were steep. The trams were old.")
    assert say(a, "What did I think of Porto?") == "Porto was lovely. The wine was great."


def test_it_says_so_when_nothing_matches(memory):
    assert (
        say(Assistant(memory, Parser(None)), "What colour is the submarine?") == "I couldn't find anything about that."
    )


def test_an_answer_comes_with_the_ranked_cards_it_was_chosen_from(memory):
    reply = Assistant(memory, Parser(None)).handle("What happened in Lisbon?", device="air", spoken_at=SPOKEN)
    assert len(reply.matches) >= 2
    assert reply.matches[0].path == reply.card  # the spoken answer is the top match
    assert all(m.title for m in reply.matches)
    assert reply.matches[0].date  # a card; the Lisbon page, listed last, has no date
    assert all(m.similarity is None for m in reply.matches)  # no embedding model in this test


def test_saving_comes_with_no_matches(memory):
    reply = assistant(memory, title="Bought a kite").handle("I bought a kite.", device="air", spoken_at=SPOKEN)
    assert reply.matches == ()


# ---------------------------------------------------------------- answers written by the model from the notes


def ask_with(memory, question, reply=None, error=False):
    llm = FakeLlm(reply=reply, error=error)
    return Assistant(memory, Parser(llm)).handle(question, device="air", spoken_at=SPOKEN), llm


def test_the_model_answers_the_question_from_the_notes_found(memory):
    reply, llm = ask_with(memory, "Who made paella?", {"found": True, "answer": "Rafael made it.", "sources": [1]})
    assert reply.text == "Rafael made it."
    assert reply.card == reply.matches[0].path
    sent = llm.asked[-1]
    assert "Who made paella?" in sent
    assert "paella" in sent.lower().split("notes:")[1]  # it reads the retrieved notes


def test_the_card_behind_the_answer_is_the_one_the_model_used(memory):
    reply, _ = ask_with(
        memory,
        "What happened in Lisbon?",
        {"found": True, "answer": f"{FRIEND} nearly lost her phone.", "sources": [2]},
    )
    assert reply.card == reply.matches[1].path


def test_when_no_note_answers_it_says_so_and_still_lists_what_it_found(memory):
    reply, _ = ask_with(memory, "Who made paella?", {"found": False, "answer": "", "sources": []})
    assert reply.text == "Your notes don't say."
    assert reply.matches  # the cards are still shown, to judge for yourself
    assert reply.card is None


@pytest.mark.parametrize(
    ("reply", "error", "how"),
    [
        (None, True, "no model"),  # not running
        (None, False, "wasn't an answer"),  # not the JSON asked for
        ({"found": True, "answer": ""}, False, "wasn't an answer"),
        ({"found": True, "answer": "[1].", "sources": [1]}, False, "'[1].'"),  # a note number is not an answer
        ({"found": True, "answer": "Note [1] says Dune.", "sources": [1]}, False, "note number"),  # can't be cut out
    ],
)
def test_without_a_usable_model_answer_it_answers_in_your_own_words(memory, reply, error, how):
    answer, _ = ask_with(memory, f"What movie did I see with {NEIGHBOR}?", reply, error)
    assert answer.text.startswith("October 4th: Dune Part Two")
    assert how in answer.how  # says why it answered without the model


@pytest.mark.parametrize(
    ("said", "spoken"),
    [
        ("Dune, like you mentioned in note [1], at the Rio.", "Dune, at the Rio."),
        ("Dune, as note 1 says.", "Dune."),
        ("Dune (see [1]).", "Dune."),
    ],
)
def test_the_model_citing_a_note_number_is_not_read_out(memory, said, spoken):
    reply, _ = ask_with(
        memory, f"What movie did I see with {NEIGHBOR}?", {"found": True, "answer": said, "sources": [1]}
    )
    assert reply.text == spoken  # the numbers are the prompt's, not the list you see


def test_when_the_model_refuses_but_both_searches_agree_it_reads_the_closest_note(vault, tmp_path):
    m = MemoryService(vault, tmp_path / "e", history=False, embedder=FakeEmbedder())
    try:
        m.scan()
        m.embed_missing()
        llm = FakeLlm(reply={"found": False, "answer": "", "sources": []})
        reply = Assistant(m, Parser(llm), min_similarity=0.2).answer("Who made paella?", SPOKEN)
        assert reply.text.startswith("I'm not sure that answers it, but the closest note says:")
        assert "paella" in reply.text.lower()
        assert reply.card == reply.matches[0].path
    finally:
        m.close()


def test_the_model_is_told_whether_a_date_is_when_it_happened_or_when_it_was_written(memory):
    _, llm = ask_with(memory, f"When is {COWORKER_NICKNAME}'s birthday?", {"found": False, "answer": "", "sources": []})
    assert "written down:" in llm.asked[-1]  # a fact's date is when it was noted, not the birthday
    _, llm = ask_with(memory, f"What movie did I see with {NEIGHBOR}?", {"found": False, "answer": "", "sources": []})
    assert "happened: October 4th" in llm.asked[-1]


@pytest.mark.parametrize("word", ["Dune", "You"])  # "who said that at the party?" "You."
def test_a_one_word_answer_is_an_answer(memory, word):
    reply, _ = ask_with(
        memory, f"What movie did I see with {NEIGHBOR}?", {"found": True, "answer": word, "sources": [1]}
    )
    assert reply.text == f"{word}."


def test_a_calendar_date_in_your_words_is_kept(memory):
    a = assistant(memory, title="Wedding date", type="fact", people=[])
    say(a, "Remember that Elena and Ravi are getting married on September 12, 2027.")
    assert say(a, "Who is getting married in 2027?") == "Elena and Ravi are getting married on September 12, 2027."


def test_a_reply_says_when_it_is_waiting_for_a_yes_or_no(memory):
    a = assistant(memory, title="Coffee with Zanele", people=["Zanele"])
    assert a.handle("Remember I had coffee with Zanele.", device="air", spoken_at=SPOKEN).asks  # Zanele is new
    assert not a.handle("yes", device="air", spoken_at=SPOKEN).asks  # answered, nothing else to ask
    assert not a.handle("Who made paella?", device="air", spoken_at=SPOKEN).asks


def test_a_model_that_runs_on_is_cut_short_and_your_own_words_are_read(memory):
    loop = "Ravi beat you at chess. Sources: [1]. " * 40  # as a small model did, until it ran out of tokens
    reply, _ = ask_with(memory, "Who beat me at chess?", {"found": True, "answer": loop, "sources": [1] * 40})
    assert "Sources" not in reply.text
    assert "Ravi" in reply.text  # the card, in your own words
    assert reply.how.startswith("your own words: the model's answer wasn't an answer")


def test_the_model_reads_different_notes_not_copies_of_one(memory):
    def note(title, summary, day):
        memory.remember(CardDraft(title=title, summary=summary, raw=summary, type="event", occurred=day))

    for day in ("2026-07-20", "2026-02-17", "2025-02-15", "2024-11-03"):
        note("Quarry swim", "Swam across the quarry lake.", day)
    note("Quarry picnic", "A picnic by the quarry lake.", "2026-08-02")
    _, llm = ask_with(memory, "What did I do at the quarry lake?", {"found": False, "answer": "", "sources": []})
    sent = llm.asked[-1]
    assert sent.count("title: Quarry swim") == 1  # read once…
    assert "the same again: February 17th, February 15th, 2025, November 3rd, 2024" in sent  # …with every time
    assert "title: Quarry picnic" in sent  # so a different note has room to be read


# ---------------------------------------------------------------- making a page by asking for one
@pytest.mark.parametrize(
    ("said", "name", "kind"),
    [
        ("Add a new person named Zanele.", "Zanele", "person"),
        ("Add a person called Zanele", "Zanele", "person"),
        ("Add a place called Nando's.", "Nando's", "place"),
        ("Create a project named Treehouse.", "Treehouse", "project"),
    ],
)
def test_asking_for_a_kind_of_page_makes_one_without_saving_a_card(memory, said, name, kind):
    a = assistant(memory, title="A birthday party nobody mentioned", kind="place")  # the model isn't asked
    assert say(a, said) == f"Created a page for {name}."
    assert [p.type for p in memory.index.resolve(name)] == [kind]
    assert not [h for h in memory.find("birthday party") if h.note.title == "A birthday party nobody mentioned"]


@pytest.mark.parametrize(
    ("said", "name", "model_says", "kind"),
    [
        ("Create a page for Zanele.", "Zanele", "person", "person"),
        ("Make a new page for sourdough baking, please.", "Sourdough baking", "topic", "topic"),
        ("Add a page about sourdough baking", "Sourdough baking", None, "topic"),  # the model unsure: a topic
    ],
)
def test_a_page_with_no_kind_is_a_person_place_or_project_only_if_clearly_one(memory, said, name, model_says, kind):
    a = Assistant(memory, Parser(FakeLlm({"kind": model_says} if model_says else {})))
    assert say(a, said) == f"Created a page for {name}."
    assert [p.type for p in memory.index.resolve(name)] == [kind]


def test_without_a_model_a_page_with_no_kind_is_a_topic(memory):
    a = Assistant(memory, Parser(None))
    assert say(a, "Create a page for Zanele.") == "Created a page for Zanele."
    assert [p.type for p in memory.index.resolve("Zanele")] == ["topic"]


def test_asking_for_a_page_that_exists_says_so(memory):
    a = assistant(memory)
    assert say(a, f"Make a page for {FRIEND}.") == f"There's already a page for {FRIEND}."
    assert len(memory.index.resolve(FRIEND)) == 1


def test_what_it_couldnt_find_is_said_with_one_full_stop(memory):
    a = Assistant(memory, Parser(FakeLlm({"intent": "open"})))
    assert say(a, "Bring up the zebra spreadsheet.") == "I couldn't find Bring up the zebra spreadsheet."


def test_asking_for_the_page_it_just_offered_answers_its_question(memory):
    a = assistant(memory, title="Coffee with Zanele", people=["Zanele"])
    say(a, "Remember I had coffee with Zanele.")
    assert say(a, "Create a page for Zanele, please.") == "Created a page for Zanele."
    assert [p.type for p in memory.index.resolve("Zanele")] == ["person"]


# ---------------------------------------------------------------- who you are
def me_pages(memory):
    return [n.title for n in memory.index.recent(type="person") if parse_card(memory.vault.read(n.path)).meta.get("me")]


@pytest.mark.parametrize("said", ["My name is Alice.", "My name's Alice", "Call me Alice."])
def test_telling_it_your_name_marks_your_page_without_saving_a_card(memory, said):
    a = assistant(memory, title="Name Alice")
    assert say(a, said) == "Got it, you're Alice."
    assert me_pages(memory) == ["Alice"]
    assert not [h for h in memory.find("Alice") if h.note.title == "Name Alice"]


def test_a_new_name_for_you_moves_the_mark(memory):
    a = assistant(memory)
    say(a, "My name is Alice.")
    say(a, "Call me Bob.")
    assert me_pages(memory) == ["Bob"]
    assert [p.type for p in memory.index.resolve("Alice")] == ["person"]  # the page stays


def test_asking_for_a_page_that_is_you_marks_it(memory):
    a = assistant(memory, title="Coffee with Alice", people=["Alice"])
    say(a, "Remember I had coffee with Alice.")
    assert say(a, "Create a page for Alice, that's me.") == "Created a page for Alice. Got it, you're Alice."
    assert me_pages(memory) == ["Alice"]


def test_the_model_is_told_who_you_are_when_it_answers(memory):
    say(assistant(memory), "My name is Alice.")
    _, llm = ask_with(memory, f"Who is {FRIEND}?", {"found": True, "answer": "A friend.", "sources": [1]})
    assert "The person asking is Alice" in llm.asked[-1]
