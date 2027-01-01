"""Remembering and recalling, end to end: what you say, what it answers, and what ends up in the vault."""

import re
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from conftest import FakeLlm, Placed
from mymind.assistant import Assistant
from mymind.core.card import CardDraft, EntityKind, strip_wikilink
from mymind.core.markdown import parse_card
from mymind.core.service import MemoryService
from mymind.nlu.parser import Parser
from mymind.testdata.seed import COWORKER_NICKNAME, FRIEND, MISHEARD, NEIGHBOR

SPOKEN = datetime(2026, 12, 19, 10, 0, tzinfo=timezone(timedelta(hours=-5)))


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


def test_an_answer_that_was_misheard_leaves_the_question_open(memory):
    a = assistant(memory, title="Coffee with Zanele", people=["Zanele"])
    say(a, "Remember I had coffee with Zanele.")
    a.use_llm(FakeLlm({"intent": "other"}))
    reply = a.handle("Now.", device="air", spoken_at=SPOKEN)
    assert reply.text == 'I heard "Now". Zanele is new. Create a page for them?'
    assert reply.asks
    assert say(a, "No.") == "OK, no page."


def test_a_few_words_that_mean_nothing_to_it_are_said_back(memory):
    a = Assistant(memory, Parser(FakeLlm({"intent": "other"})))
    assert say(a, "And do.") == 'I heard "And do", and I\'m not sure what you meant.'
    assert "I heard" not in say(a, "Well, the thing about the garden is that it was sort of, um, you know.")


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
            "Thursday the 17th: Movie night at my place. Arrival's nonlinear time stuck with both of us.",
        ),
        (
            f"What movie did I see with {NEIGHBOR}?",
            f"October 4th: Dune Part Two at the IMAX with {NEIGHBOR}. The sandworm riding scene was unreal.",
        ),
        (
            "Where did we get lost in Lisbon?",
            f"May 14th, 2023: {FRIEND} and I got completely lost in the Alfama alleys and ended up at a tiny fado bar.",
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
    assert say(a, "Who is my wife?") == "My wife is Ana and my partner is Sam."


def test_the_answer_says_only_what_you_said_not_what_the_model_added(memory):
    a = assistant(memory, title="Favorite color is blue", type="fact", people=[])
    say(a, "Remember that I like the colour blue.")
    assert say(a, "What colour do I like?") == "I like the colour blue."


def test_time_words_are_said_afresh_from_today(memory):
    a = assistant(memory, title="Fed the neighbour's cat", type="event", people=[], when="yesterday")
    say(a, "Yesterday I fed the neighbour's cat.")
    assert say(a, "When did I feed the neighbour's cat?") == "Yesterday: I fed the neighbour's cat."
    later = a.handle("When did I feed the neighbour's cat?", device="air", spoken_at=SPOKEN + timedelta(days=30))
    assert later.text == "December 18th, 2026: I fed the neighbour's cat."  # asked in the new year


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


def without_day(reply):
    """An answer without the day it comes from, which is added to it."""
    return re.sub(r" That's from [^.]+\.", "", reply.text, count=1)


def test_the_model_answers_the_question_from_the_notes_found(memory):
    reply, llm = ask_with(memory, "Who made paella?", {"found": True, "answer": "Rafael made it.", "sources": [1]})
    assert without_day(reply) == "Rafael made it."
    assert reply.card == reply.matches[0].path
    sent = llm.asked[-1]
    assert "Who made paella?" in sent
    assert "paella" in sent.lower().split("notes:")[1]  # it reads the retrieved notes


def test_the_card_behind_the_answer_is_the_one_the_model_used(memory):
    reply, llm = ask_with(
        memory,
        "What happened in Lisbon?",
        {"found": True, "answer": f"{FRIEND} nearly lost her phone.", "sources": [2]},
    )
    second = llm.asked[-1].split("[2] ")[1].split("title: ")[1].split("\n")[0]
    assert reply.card == next(m.path for m in reply.matches if m.title == second)


def test_the_model_reads_its_notes_oldest_first(memory):
    for day, code in (("2026-08-24", "9025"), ("2026-02-12", "4471"), ("2026-10-02", "3310")):
        text = f"The garage code is {code}."
        memory.remember(CardDraft(title=f"Garage code {code}", summary=text, raw=text, type="fact", occurred=day))
    reply, llm = ask_with(memory, "What's the garage code?", {"found": True, "answer": "3310.", "sources": [3]})
    sent = llm.asked[-1]
    assert sent.index("4471") < sent.index("9025") < sent.index("3310")
    assert reply.card == next(m.path for m in reply.matches if m.title == "Garage code 3310")


def test_an_answer_that_names_no_note_is_put_down_to_the_best_one(memory):
    memory.remember(CardDraft(title="Garage", summary="Swept the garage.", raw="", type="event", occurred="2026-01-02"))
    text = "The garage code is 9025."
    memory.remember(CardDraft(title="Garage code", summary=text, raw=text, type="fact", occurred="2026-08-24"))
    reply, _ = ask_with(memory, "What's the garage code?", {"found": True, "answer": "9025.", "sources": []})
    assert reply.card == reply.matches[0].path


def test_when_no_note_answers_it_says_so_and_still_lists_what_it_found(memory):
    reply, _ = ask_with(memory, "Who made paella?", {"found": False, "answer": "", "sources": []})
    assert reply.text == "My notes don't say."
    assert reply.matches  # the cards are still shown, to judge for yourself
    assert reply.card is None


@pytest.mark.parametrize(
    ("reply", "error", "how"),
    [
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


def test_when_the_model_doesnt_reply_the_closest_note_is_not_passed_off_as_its_answer(memory):
    reply, _ = ask_with(memory, f"What movie did I see with {NEIGHBOR}?", error=True)
    assert reply.text.startswith("My language model didn't answer. The closest note says: October 4th: Dune Part Two")
    assert "didn't reply" in reply.how


def test_with_no_model_set_up_your_own_words_are_the_answer(memory):
    reply = Assistant(memory, Parser(None)).answer(f"What movie did I see with {NEIGHBOR}?", SPOKEN)
    assert reply.text.startswith("October 4th: Dune Part Two")


@pytest.mark.parametrize(
    ("said", "spoken"),
    [
        ("Dune, like I mentioned in note [1], at the Rio.", "Dune, at the Rio."),
        ("Dune, as note 1 says.", "Dune."),
        ("Dune (see [1]).", "Dune."),
    ],
)
def test_the_model_citing_a_note_number_is_not_read_out(memory, said, spoken):
    reply, _ = ask_with(
        memory, f"What movie did I see with {NEIGHBOR}?", {"found": True, "answer": said, "sources": [1]}
    )
    assert without_day(reply) == spoken  # the numbers are the prompt's, not the list you see


NO_ANSWER = {"found": False, "answer": "", "sources": []}


@pytest.fixture
def placed(tmp_path):
    """Notes at a set similarity to every question, by title."""
    opened = []

    def make(**similarity):
        m = MemoryService(tmp_path / "pv", tmp_path / "ps", history=False, embedder=Placed(**similarity))
        opened.append(m)
        for title in similarity:
            text = f"{title} was in the attic."
            m.remember(CardDraft(title=title, summary=text, raw=text, type="fact", occurred="2026-12-01"))
        m.embed_missing()  # not left to the background: the question may come first
        return Assistant(m, Parser(FakeLlm(reply=NO_ANSWER)), min_similarity=0.6)

    yield make
    for m in opened:
        m.close()


def test_when_the_model_finds_no_answer_the_closest_note_is_read_flagged_as_unsure(placed):
    reply = placed(Ladder=0.7, Lamp=0.75).answer("Where could the lamp be?", SPOKEN)  # both searches put it first
    assert reply.text.startswith("I'm not sure that answers it, but the closest note says: ")
    assert reply.card in {m.path for m in reply.matches}


def test_a_note_that_is_only_close_in_meaning_is_not_offered_as_the_closest(placed):
    reply = placed(Ladder=0.75, Lamp=0.7).answer("Where could the lamp be?", SPOKEN)
    assert reply.matches
    assert reply.text == "My notes don't say."


def test_a_note_that_only_shares_words_is_not_offered_as_the_closest(placed):
    reply = placed(Ladder=0.3, Lamp=0.2).answer("Where is the attic lamp?", SPOKEN)
    assert reply.matches
    assert reply.text == "My notes don't say."


@pytest.mark.parametrize("question", ["What do I think about the ladder?", "How do I feel about the ladder?"])
def test_a_note_is_never_offered_as_your_opinion(placed, question):
    reply = placed(Ladder=0.9).answer(question, SPOKEN)
    assert reply.matches
    assert reply.text == "My notes don't say."


def dated(memory, answer, *days, sources=None, question="Where is the ladder?", **draft):
    """The reply to `question` when the model says `answer` from notes of these `days`."""
    for n, day in enumerate(days):
        text = f"Put the ladder by wall {n}."
        kw = {"type": "event", "occurred": day, **draft}
        memory.remember(CardDraft(title=f"Ladder {n}", summary=text, raw=text, **kw), created=SPOKEN)
    found = {"found": True, "answer": answer, "sources": sources or [*range(1, len(days) + 1)]}
    return ask_with(memory, question, found)[0].text


@pytest.mark.parametrize(
    ("day", "said"),
    [
        ("2026-12-18", "By the wall. That's from yesterday."),
        ("2026-12-17", "By the wall. That's from Thursday the 17th."),
        ("2026-03-03", "By the wall. That's from March 3rd."),
        ("2025-03-03", "By the wall. That's from March 3rd, 2025."),
    ],
)
def test_an_answer_says_which_day_it_comes_from(empty_memory, day, said):
    assert dated(empty_memory, "By the wall.", day) == said


@pytest.mark.parametrize("answer", ["On March 3rd, by the wall.", "By the wall, in March.", "By the wall, 2026-03-03."])
def test_a_day_the_answer_already_gives_is_not_said_again(empty_memory, answer):
    assert dated(empty_memory, answer, "2026-03-03") == answer


def test_a_word_that_only_looks_like_the_month_doesnt_count_as_the_day(empty_memory):
    assert dated(empty_memory, "It may be by the wall.", "2026-05-09").endswith("That's from May 9th.")


def test_an_answer_from_notes_of_several_days_names_none(empty_memory):
    assert dated(empty_memory, "By two walls.", "2026-03-03", "2026-05-09") == "By two walls."


def test_the_day_is_the_one_of_the_note_used_not_of_others_read(empty_memory):
    said = dated(empty_memory, "By the wall.", "2026-03-03", "2026-05-09", sources=[2])
    assert said == "By the wall. That's from May 9th."


def test_a_plan_is_from_the_day_you_noted_it_not_the_day_it_is_for(empty_memory):
    said = dated(empty_memory, "Moving the ladder.", "2026-12-28", type="task")
    assert said == "Moving the ladder. That's from today."


def test_an_answer_from_a_page_names_no_day(empty_memory):
    rel = empty_memory.set_me("Alice")
    empty_memory.edit_card(rel, lambda c: replace(c, summary="A nurse who paints."), "about me")
    found = {"found": True, "answer": "I'm a nurse.", "sources": [1]}
    assert ask_with(empty_memory, "What's my job?", found)[0].text == "I'm a nurse."


def test_the_model_is_told_whether_a_date_is_when_it_happened_or_when_it_was_written(memory):
    _, llm = ask_with(memory, f"When is {COWORKER_NICKNAME}'s birthday?", {"found": False, "answer": "", "sources": []})
    assert "written down:" in llm.asked[-1]  # a fact's date is when it was noted, not the birthday
    _, llm = ask_with(memory, f"What movie did I see with {NEIGHBOR}?", {"found": False, "answer": "", "sources": []})
    assert "happened: October 4th" in llm.asked[-1]


@pytest.mark.parametrize("word", ["Dune", "Me", "9025", "3:41", "$240"])  # "who said that at the party?" "Me."
def test_a_one_word_answer_is_an_answer(memory, word):
    reply, _ = ask_with(
        memory, f"What movie did I see with {NEIGHBOR}?", {"found": True, "answer": word, "sources": [1]}
    )
    assert without_day(reply) == f"{word}."


@pytest.mark.parametrize(
    ("said", "asked", "answer"),
    [
        ("The dentist appointment is next Friday.", "What about the dentist appointment?", "is December 25th, 2026."),
        ("The dentist appointment is tomorrow.", "What about the dentist appointment?", "is December 20th, 2026."),
        ("I need the report by next Friday.", "What about the report?", "I need the report by December 25th, 2026."),
    ],
)
def test_a_day_a_note_names_is_said_as_its_date(memory, said, asked, answer):
    a = assistant(memory, title="Something to remember", type="fact", people=[])
    say(a, said)
    later = a.handle(asked, device="air", spoken_at=SPOKEN + timedelta(days=30))
    assert later.text.endswith(answer)


def test_a_days_date_is_said_once(memory):
    a = assistant(memory, title="Dentist appointment", type="event", people=[], when="next Friday")
    say(a, "The dentist appointment is next Friday.")
    later = a.handle("When is the dentist appointment?", device="air", spoken_at=SPOKEN + timedelta(days=30))
    assert later.text == "The dentist appointment is December 25th, 2026."


def test_every_day_a_note_names_is_said_as_its_date(memory):
    a = assistant(memory, title="Dentist moved", type="fact", people=[])
    say(a, "The dentist moved me from tomorrow to next Friday.")
    assert say(a, "What about the dentist?") == "The dentist moved me from tomorrow to Friday the 25th."


def test_a_time_with_no_exact_day_is_kept_with_the_day_it_was_said(memory):
    a = assistant(memory, title="Started running", type="fact", people=[])
    say(a, "I started running last month.")
    later = a.handle("What about running?", device="air", spoken_at=SPOKEN + timedelta(days=30))
    assert later.text == "December 19th, 2026: I started running last month."


def test_the_models_instructions_hold_no_made_up_facts_it_could_answer_with(memory):
    _, llm = ask_with(memory, "Who made paella?", {"found": False, "answer": "", "sources": []})
    assert not [fact for fact in ("Nora", "Hale", "bread", "apple pie") if fact in llm.told[-1]]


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
    loop = "Ravi beat me at chess. Sources: [1]. " * 40  # as a small model did, until it ran out of tokens
    reply, _ = ask_with(memory, "Who beat me at chess?", {"found": True, "answer": loop, "sources": [1] * 40})
    assert "Sources" not in reply.text
    assert "Ravi" in reply.text  # the card, in your own words
    assert reply.how.startswith("your own words: the model's answer wasn't an answer")


def test_the_model_reads_every_note_listed_with_the_answer(memory):
    lakes = ("Quarry", "Mirror", "Heron", "Otter", "Birch")
    for i, lake in enumerate(lakes, 1):
        text = f"Swam in {lake} lake."
        memory.remember(CardDraft(title=f"{lake} swim", summary=text, raw=text, type="event", occurred=f"2026-07-0{i}"))
    reply, llm = ask_with(memory, "Which lakes have I swam in?", {"found": True, "answer": "Five.", "sources": [1]})
    assert {m.title for m in reply.matches} == {f"{lake} swim" for lake in lakes}
    assert all(f"title: {lake} swim" in llm.asked[-1] for lake in lakes)


def swims(memory, n, words=""):
    """`n` different notes that all answer SWAM."""
    for i in range(n):
        text = f"Swam in lake {i}. {words}".strip()
        day = f"2026-07-{i % 28 + 1:02d}"
        memory.remember(CardDraft(title=f"Swim {i}", summary=text, raw=text, type="event", occurred=day))


SWAM = "Where have I swam in a lake?"
FOUND = {"found": True, "answer": "Many.", "sources": [1]}


def test_a_dozen_notes_that_match_are_all_read_and_listed(memory):
    swims(memory, 12)
    reply, llm = ask_with(memory, SWAM, FOUND)
    assert {m.title for m in reply.matches} == {f"Swim {i}" for i in range(12)}
    assert all(f"title: Swim {i}\n" in llm.asked[-1] for i in range(12))
    assert without_day(reply) == "Many."


@pytest.mark.parametrize(
    ("answer", "said"), [(FOUND, "Many."), ({"found": False, "answer": "", "sources": []}, "My notes don't say.")]
)
def test_when_not_every_match_fits_the_model_the_answer_says_so(memory, answer, said):
    swims(memory, 40, "The water was cold and clear. " * 20)
    reply, llm = ask_with(memory, SWAM, answer)
    read = llm.asked[-1].count("title: ")
    assert 1 < read < 40
    assert len(reply.matches) == read
    assert without_day(reply) == f"{said} I could only read {read} of the 40 notes that match."
    assert len(llm.told[-1]) + len(llm.asked[-1]) < 3.5 * llm.context_tokens  # about 4 characters a token in English


def test_a_model_that_can_read_more_is_given_more(memory):
    swims(memory, 40, "The water was cold and clear. " * 20)
    llm = FakeLlm(reply=FOUND)
    llm.context_tokens = 32_000
    reply = Assistant(memory, Parser(llm)).handle(SWAM, device="air", spoken_at=SPOKEN)
    assert llm.asked[-1].count("title: ") == 40
    assert without_day(reply) == "Many."


def test_your_page_is_read_even_when_not_every_match_fits(memory):
    rel = memory.set_me("Alice")
    memory.edit_card(rel, lambda c: replace(c, summary="A nurse who paints."), "about me")
    swims(memory, 40, "The water was cold and clear. " * 20)
    _, llm = ask_with(memory, SWAM, FOUND)
    assert "A nurse who paints." in llm.asked[-1]


def test_an_answer_that_lists_several_things_is_said_in_full(memory):
    listed = "I watched " + ", ".join(f"the film Number {n} with a friend" for n in range(1, 13)) + "."
    assert len(listed) > 400
    reply, _ = ask_with(
        memory, f"What movie did I see with {NEIGHBOR}?", {"found": True, "answer": listed, "sources": [1]}
    )
    assert without_day(reply) == listed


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


# ---------------------------------------------------------------- about you (design §8.2)
def me_pages(memory):
    return [n.title for n in memory.index.recent(type="person") if parse_card(memory.vault.read(n.path)).meta.get("me")]


def test_something_about_you_is_kept_and_linked_to_your_about_me_page(memory):
    a = assistant(memory, title="Allergic to cats", type="fact", people=[], about_me=True)
    say(a, "I'm allergic to cats.")
    assert me_pages(memory) == ["Me"]  # made the first time it's needed
    fact, _ = card(memory, "Allergic to cats")
    assert [strip_wikilink(str(p)) for p in fact.meta["people"]] == ["Me"]


def test_with_an_about_me_page_already_there_it_is_linked_to_that_one(memory):
    memory.set_me("Alice")
    a = assistant(memory, title="Name Alice", type="fact", people=["Alice"], about_me=True)
    say(a, "My name is Alice.")
    assert me_pages(memory) == ["Alice"]
    name, _ = card(memory, "Name Alice")
    assert [strip_wikilink(str(p)) for p in name.meta["people"]] == ["Alice"]


def test_a_memory_not_about_you_makes_no_about_me_page(memory):
    say(assistant(memory, title="Coffee", people=[]), "Had a coffee.")
    assert me_pages(memory) == []


def test_the_model_is_told_who_you_are_whatever_it_is_understanding(memory):
    memory.set_me("Alice")
    llm = FakeLlm({"intent": "remember", "title": "Lunch", "type": "event"})
    a = Assistant(memory, Parser(llm))
    say(a, "Had lunch in the park.")
    other = FakeLlm({"intent": "remember", "title": "Supper", "type": "event"})
    a.use_llm(other)  # switched in settings
    say(a, "Had supper by the canal.")
    assert all("helping is Alice" in told for told in [*llm.told, *other.told])
    assert llm.told
    assert other.told


def test_until_your_page_has_your_name_the_model_isnt_given_one(memory):
    memory.about_me("Me")
    llm = FakeLlm({"intent": "remember", "title": "Lunch", "type": "event"})
    say(Assistant(memory, Parser(llm)), "Had lunch in the park.")
    assert "helping is" not in llm.told[-1]


def test_the_model_answers_as_you_not_as_your_helper(memory):
    memory.set_me("Alice")
    answer = {"found": True, "answer": "Rafael.", "sources": [1]}
    _, llm = ask_with(memory, "Who made paella?", answer)
    switched = FakeLlm(reply=answer)
    a = Assistant(memory, Parser(llm))
    a.use_llm(switched)  # in settings
    a.answer("Who made paella?", SPOKEN)
    for told in (llm.told[-1], switched.told[-1]):
        assert "You are Alice" in told
        assert "helping" not in told


@pytest.mark.parametrize("page", [None, "Me"])
def test_without_your_name_the_model_still_answers_as_you(memory, page):
    if page:
        memory.about_me(page)
    _, llm = ask_with(memory, "Who made paella?", {"found": True, "answer": "Rafael.", "sources": [1]})
    assert "You are the person who wrote the notes" in llm.told[-1]
    assert "You are Me" not in llm.told[-1]


def test_who_am_i_is_answered_from_your_page_though_no_search_finds_it(memory):
    rel = memory.set_me("Alice")
    memory.edit_card(rel, lambda c: replace(c, summary="A nurse who paints."), "about me")
    memory.remember(CardDraft("Allergy", "Allergic to cats.", people=["Alice"]))
    reply = {"found": True, "answer": "I'm Alice, a nurse who paints.", "sources": [1]}
    said, llm = ask_with(memory, "Who am I?", reply)
    assert said.text == "I'm Alice, a nurse who paints."
    assert said.card == rel
    assert "A nurse who paints." in llm.asked[-1]
    assert "Allergic to cats." in llm.asked[-1]


def test_your_page_is_read_beside_what_a_search_finds(memory):
    rel = memory.set_me("Alice")
    memory.edit_card(rel, lambda c: replace(c, summary="A nurse who paints."), "about me")
    _, llm = ask_with(memory, f"Who is {FRIEND}?", {"found": True, "answer": "A friend.", "sources": [1]})
    assert "A nurse who paints." in llm.asked[-1]


def test_when_nothing_is_found_and_your_page_doesnt_say_it_says_so(memory):
    memory.set_me("Alice")
    said, _ = ask_with(memory, "Who am I?", {"found": False, "answer": "", "sources": []})
    assert said.text == "I couldn't find anything about that."


def test_a_note_read_out_says_the_linked_names_without_brackets(memory):
    a = assistant(memory, title="Film night", type="fact", people=["Alice", "Bob"])
    say(a, "Remember that I watched Dune with [[Alice]] and [[Bob Smith|Bob]].")
    assert say(a, "Who did I watch Dune with?") == "I watched Dune with Alice and Bob."


def test_the_models_answer_is_spoken_without_wikilink_brackets(memory):
    reply, _ = ask_with(
        memory,
        f"What movie did I see with {NEIGHBOR}?",
        {"found": True, "answer": f"I saw Dune with [[{NEIGHBOR}]].", "sources": [1]},
    )
    assert without_day(reply) == f"I saw Dune with {NEIGHBOR}."


def test_answers_are_worded_freely_but_what_you_said_is_understood_strictly(memory):
    understanding = FakeLlm({"intent": "remember", "title": "Bought a kite", "type": "event"})
    say(Assistant(memory, Parser(understanding)), "I bought a kite.")
    assert set(understanding.temperatures) == {0.0}  # understanding what was said: the same every time
    llm = FakeLlm(reply={"found": True, "answer": "I bought a kite.", "sources": [1]})
    reply = Assistant(memory, Parser(llm), answer_temperature=0.5).answer("What about the kite?", SPOKEN)
    assert without_day(reply) == "I bought a kite."
    assert llm.temperatures == [0.5]  # the answer itself: worded with some freedom


def test_a_new_named_event_is_on_the_card_and_offered_a_page(memory):
    a = assistant(memory, intent="remember", title="A week in the desert", type="event", events=["Burning Man"])
    reply = say(a, "I spent a week at Burning Man.")
    assert reply == "Saved: A week in the desert. Burning Man is new. Create a page for it?"
    assert card(memory, "A week in the desert")[0].meta["topics"] == ["[[Burning Man]]"]
    say(a, "yes")
    assert memory.index.resolve("Burning Man")[0].type == "topic"


def test_a_first_name_links_to_the_only_one_who_has_it_and_asks_once_there_are_two(memory):
    first = memory.add_entity(EntityKind.PERSON, "Zanele Moyo")
    page = memory.vault.read(first)
    assert say(assistant(memory, title="Lunch", people=["Zanele"]), "Remember lunch with Zanele.") == "Saved: Lunch."
    assert card(memory, "Lunch")[0].meta["people"] == ["[[Zanele Moyo]]"]
    memory.add_entity(EntityKind.PERSON, "Zanele Dube")
    for title in ("Supper", "Brunch"):  # the first answer isn't remembered as a default
        a = assistant(memory, title=title, people=["Zanele"])
        assert say(a, f"Remember {title} with Zanele.") == f"Saved: {title}. Did you mean Zanele Dube?"
        assert say(a, "yes") == "Fixed: Zanele Dube."
        assert card(memory, title)[0].meta["people"] == ["[[Zanele Dube]]"]
    assert memory.vault.read(first) == page  # no alias either


def test_namesakes_are_asked_about_in_turn_then_a_new_page(memory):
    memory.add_entity(EntityKind.PERSON, "Zanele Dube")
    memory.add_entity(EntityKind.PERSON, "Zanele Moyo")
    a = assistant(memory, title="Lunch", people=["Zanele"])
    assert say(a, "Remember lunch with Zanele.") == "Saved: Lunch. Did you mean Zanele Dube?"
    assert say(a, "no") == "Did you mean Zanele Moyo?"
    assert say(a, "no") == "Zanele is new. Create a page for them?"
