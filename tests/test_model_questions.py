"""Interview questions the model writes about the sparsest subjects in the vault (design §14, item 9)."""

import re
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from conftest import FakeLlm
from mymind.assistant import Assistant
from mymind.core.card import CardDraft, EntityKind
from mymind.core.markdown import parse_card
from mymind.interview import Interview
from mymind.nlu.llm import LlmError
from mymind.nlu.parser import Parser
from mymind.questions import REST, ModelQuestions, VaultQuestions, bench

NOW = datetime(2026, 12, 19, 10, 0, tzinfo=timezone(timedelta(hours=-5)))
LONG = " ".join(["The day was long and full of small things worth keeping."] * 8)
TEMPLATE = "Tell me something about {}."  # asked when the model can't write a question


@pytest.fixture
def memory(empty_memory):
    return empty_memory


class Clock:
    def __init__(self):
        self.now = NOW

    def __call__(self):
        return self.now


class Writer:
    """A model that writes interview questions: the ones given, in turn, or else one about the note's title.
    Records what it was shown and how freely it was asked to write. Asked whether a question is about its subject, it
    says no to those in `strays`, which may give what it says each is about instead (Bob, otherwise). `details`: what it
    says each question suggests; `closed`: the questions it says yes or no would answer."""

    name = "fake-writer"

    def __init__(self, *questions, error=False, strays=(), details=None, closed=()):
        self.questions = list(questions)
        self.error = error
        self.strays = strays
        self.details = details or {}
        self.closed = closed
        self.shown: list[str] = []
        self.temperatures: list[float] = []

    def complete_json(self, system, user, schema, temperature=0.0):
        if "about_subject" in schema["properties"]:
            question = user.rpartition("question: ")[2]
            about = self.strays.get(question, "Bob") if isinstance(self.strays, dict) else "Bob"
            stray = question in self.strays
            return {
                "mainly_about": about if stray else "the subject",
                "about_subject": not stray,
                "details": self.details.get(question, []),
                "yes_or_no": question in self.closed,
            }
        self.shown.append(f"{system}\n{user}")
        self.temperatures.append(temperature)
        if self.error:
            raise LlmError("model not running")
        if self.questions:
            return {"question": self.questions.pop(0)}
        title = re.search(r"^title: (.*)$", user, re.MULTILINE)
        return {"question": f"What else happened with {title.group(1) if title else '?'}?"}


def card(memory, title, *, people=(), places=(), summary="", type="thought", occurred="2026-12-01"):
    memory.remember(
        CardDraft(title, summary or title, type=type, occurred=occurred, people=list(people), places=list(places))
    )


def page(memory, kind, name, notes=""):
    rel = memory.add_entity(kind, name)
    if notes:
        memory.edit_card(rel, lambda c: replace(c, summary=notes), "notes")


def source(memory, tmp_path, model, clock=None, temperature=0.5):
    clock = clock or Clock()
    gaps = VaultQuestions(memory.index, tmp_path / "asked.json", now=clock)
    return ModelQuestions(memory.index, gaps, lambda: model, temperature=temperature, now=clock)


def first_subjects(questions, n=10):
    """What each subject's opening question is about, in the order they'd be asked in one interview."""
    about, covered = [], []
    while len(about) < n and (ask := questions.new_subject(avoid=covered)):
        about.append(ask.about)
        covered.append(ask.subject)
    return about


def test_a_much_mentioned_subject_with_little_written_is_asked_about_first(memory, tmp_path):
    page(memory, EntityKind.PLACE, "Florida Keys", "Went in 2019.")
    for day in ("Sunburn", "Key lime pie", "Lost the snorkel"):
        card(memory, day, places=["Florida Keys"])
    card(memory, "Trip journal", summary=LONG)
    model = Writer("What was the best part of your trip to the Florida Keys?")
    ask = source(memory, tmp_path, model).new_subject()
    assert ask is not None
    assert ask.text == "What was the best part of your trip to the Florida Keys?"
    assert ask.about == "Florida Keys"
    assert "Went in 2019." in model.shown[0]  # it reads the note, to ask what the note doesn't say
    assert "Sunburn" in model.shown[0]  # and what's linked to it


def test_a_note_with_few_links_comes_before_one_with_many(memory, tmp_path):
    card(memory, "Picnic by the river", people=["Alice", "Bob", "Charlie"], places=["The river"])
    card(memory, "Picnic in the garden")
    assert first_subjects(source(memory, tmp_path, Writer()))[0] == "Picnic in the garden"


def test_a_short_note_comes_before_a_long_one(memory, tmp_path):
    card(memory, "Trip journal", summary=LONG)
    card(memory, "Saw a heron")
    assert first_subjects(source(memory, tmp_path, Writer()))[:2] == ["Saw a heron", "Trip journal"]


def test_the_model_writes_freely_in_the_listeners_language(memory, tmp_path):
    card(memory, "Saw a heron")
    model = Writer("Wo hast du den Reiher gesehen?")
    questions = source(memory, tmp_path, model, temperature=0.7)
    interview = Interview.start(questions, language="de")
    assert interview is not None
    assert interview.question.text == "Wo hast du den Reiher gesehen?"
    assert "German" in model.shown[0]
    assert model.temperatures == [0.7]


def test_a_follow_up_builds_on_what_you_just_said(memory, tmp_path):
    card(memory, "Saw a heron")
    model = Writer("Where did you see the heron?", "What was it doing by the canal?")
    interview = Interview.start(source(memory, tmp_path, model))
    assert interview is not None
    follow = interview.answered("By the canal, on my walk to work.")
    assert follow is not None
    assert follow.text == "What was it doing by the canal?"
    assert follow.about == "Saw a heron"
    assert "Where did you see the heron?" in model.shown[1]
    assert "By the canal, on my walk to work." in model.shown[1]


def test_when_the_model_has_nothing_more_to_ask_it_moves_to_another_subject(memory, tmp_path):
    card(memory, "Saw a heron")
    card(memory, "Trip journal", summary=LONG)
    model = Writer("Where did you see the heron?", "", "What was the trip?")
    interview = Interview.start(source(memory, tmp_path, model))
    assert interview is not None
    nxt = interview.answered("By the canal.")
    assert nxt is not None
    assert nxt.about == "Trip journal"


@pytest.mark.parametrize(
    "written",
    [
        "",  # nothing
        "Tell me about the heron.",  # not a question
        "Where was it? Who was with you?",  # two questions at once
        "What " + "very " * 40 + "long question is this?",  # rambling
        "[1] says a heron: where?",  # the prompt's numbering
    ],
)
def test_an_unusable_question_falls_back_to_a_plain_one(memory, tmp_path, written):
    card(memory, "Saw a heron")
    ask = source(memory, tmp_path, Writer(written)).new_subject()
    assert ask is not None
    assert ask.text == TEMPLATE.format("Saw a heron")


def test_a_model_that_doesnt_answer_falls_back_to_a_plain_question(memory, tmp_path):
    card(memory, "Saw a heron")
    ask = source(memory, tmp_path, Writer(error=True)).new_subject()
    assert ask is not None
    assert ask.text == TEMPLATE.format("Saw a heron")


def test_a_link_in_the_question_is_said_as_its_words(memory, tmp_path):
    card(memory, "Saw a heron")
    ask = source(memory, tmp_path, Writer("Was [[Alice]] with you?")).new_subject()
    assert ask is not None
    assert ask.text == "Was Alice with you?"


def test_without_a_model_the_vaults_gaps_are_asked_as_before(memory, tmp_path):
    card(memory, "Climbing", people=["Bob"])
    card(memory, "Bouldering", people=["Bob"])
    ask = source(memory, tmp_path, None).new_subject()
    assert ask is not None
    assert ask.text == "How did you meet Bob?"


def test_a_subject_asked_about_rests_for_a_while(memory, tmp_path):
    card(memory, "Saw a heron")
    clock = Clock()
    interview = Interview.start(source(memory, tmp_path, Writer(), clock))
    assert interview is not None
    interview.answered("By the canal.")
    clock.now += REST - timedelta(days=1)
    assert Interview.start(source(memory, tmp_path, Writer(), clock)) is None
    clock.now += timedelta(days=2)
    again = Interview.start(source(memory, tmp_path, Writer(), clock))
    assert again is not None
    assert again.question.about == "Saw a heron"


def test_a_skipped_subject_rests_too(memory, tmp_path):
    card(memory, "Saw a heron")
    clock = Clock()
    interview = Interview.start(source(memory, tmp_path, Writer(), clock))
    assert interview is not None
    assert interview.skip() is None
    assert Interview.start(source(memory, tmp_path, Writer(), clock)) is None


def interviewed(memory, tmp_path, writer):
    llm = FakeLlm({"intent": "remember", "title": "An answer", "type": "event", "when": None, "people": [],
                   "places": [], "tags": []})  # fmt: skip
    a = Assistant(memory, Parser(llm), questions=source(memory, tmp_path, writer))
    return lambda text: a.handle(text, device="air", spoken_at=NOW)


def test_an_answer_is_added_to_the_card_it_is_about(memory, tmp_path):
    card(memory, "Saw a heron")
    say = interviewed(memory, tmp_path, Writer("Where did you see the heron?"))
    assert say("Ask me a question.").text == "Where did you see the heron?"
    reply = say("By the canal, on my walk.")
    filed = parse_card(memory.vault.read(reply.card))
    assert filed.title == "Saw a heron"
    assert "Where did you see the heron?" in filed.extra
    assert "By the canal, on my walk." in filed.extra


def test_answers_never_become_something_to_ask_about(memory, tmp_path):
    card(memory, "Saw a heron")
    card(memory, "Trip journal", summary=LONG)
    say = interviewed(memory, tmp_path, Writer("Where was it?", "", "What was the trip?", ""))
    say("Ask me a question.")
    assert say("By the canal.").text.endswith("What was the trip?")
    assert say("A week in the hills.").text.endswith("That's all I have to ask for now.")


def answer_card(memory, title, question, words, **details):
    """An interview answer as saved before 0.6: a card of its own."""
    draft = CardDraft(title, words, words, extra=f"## Question\n\n{question}", **details)
    return memory.remember(draft, created=NOW)[1]


def test_an_old_answer_card_is_not_asked_about(memory, tmp_path):
    page(memory, EntityKind.PERSON, "Alice")
    answer_card(memory, "Met on an app", "How did you meet Alice?", "On a dating app.", people=["Alice"])
    assert first_subjects(source(memory, tmp_path, Writer())) == ["Alice"]


def test_the_model_reads_what_linked_notes_say_both_ways(memory, tmp_path):
    page(memory, EntityKind.PLACE, "The river", "Cold even in August.")
    card(memory, "Picnic", places=["The river"])
    for i in range(12):
        card(memory, f"Swim {i}", places=["The river"], summary=LONG)
    answer_card(memory, "Found on a map", "How did you find it?", "On an old map.", places=["The river"])
    model = Writer()
    questions = source(memory, tmp_path, model)
    covered = []
    while ask := questions.new_subject(avoid=covered):
        covered.append(ask.subject)
    shown = {re.search(r"^title: (.*)$", s, re.MULTILINE).group(1): s for s in model.shown}
    assert "Cold even in August." in shown["Picnic"]  # what it links to
    assert "On an old map." in shown["The river"]  # what links to it, answers first
    assert max(map(len, model.shown)) < 10_000  # about 2,500 tokens


@pytest.mark.parametrize("again", ["How did you meet Alice?", "How did you first meet Alice?"])
def test_an_answered_question_is_not_asked_again_about_a_linked_note(memory, tmp_path, again):
    page(memory, EntityKind.PERSON, "Alice", LONG)
    rel = memory.index.resolve("Alice")[0].path
    memory.edit_card(rel, lambda c: c.with_answer("How did you meet Alice?", "On an app.", "2026-12-18"), "answer")
    card(memory, "Dinner", people=["Alice"])
    ask = source(memory, tmp_path, Writer(again, "What did you eat?")).new_subject()
    assert ask is not None
    assert ask.text == "What did you eat?"  # sent back, and written again


def test_the_same_question_about_someone_else_can_be_asked(memory, tmp_path):
    page(memory, EntityKind.PERSON, "Alice", LONG)
    rel = memory.index.resolve("Alice")[0].path
    memory.edit_card(rel, lambda c: c.with_answer("How did you meet Alice?", "On an app.", "2026-12-18"), "answer")
    page(memory, EntityKind.PERSON, "Alicia", "[[Alice]]'s sister.")
    card(memory, "Dinner", people=["Alicia"])
    ask = source(memory, tmp_path, Writer("How did you meet Alicia?")).new_subject()
    assert ask is not None
    assert ask.text == "How did you meet Alicia?"


def acquaintances(memory):
    """Alice's page is nearly empty; Bob's, linked to it, says a lot, some of it about her."""
    page(memory, EntityKind.PERSON, "Alice", "A friend.")
    page(memory, EntityKind.PERSON, "Bob", f"{LONG}\n\n## Work\n\nBob bakes bread.\n\n## Home\n\nLives with [[Alice]].")
    return memory


ABOUT_BOB = "How did meeting Bob through Alice change your life?"


def test_a_question_that_isnt_about_the_subject_is_sent_back(memory, tmp_path):
    model = Writer(ABOUT_BOB, "What do you admire about Alice?", strays=[ABOUT_BOB])
    ask = source(acquaintances(memory), tmp_path, model).new_subject()
    assert ask is not None
    assert ask.text == "What do you admire about Alice?"
    assert ABOUT_BOB in model.shown[1]  # so it doesn't write it again
    assert "That is about Bob. Ask about Alice." in model.shown[1]


@pytest.mark.parametrize("kind", [EntityKind.PLACE, EntityKind.PROJECT, EntityKind.TOPIC])
def test_so_is_one_that_strays_from_a_place_or_anything_else(memory, tmp_path, kind):
    page(memory, kind, "The lake house")
    strays = "What does Bob do for a living?"
    ask = source(memory, tmp_path, Writer(strays, "Who built the lake house?", strays=[strays])).new_subject()
    assert ask is not None
    assert ask.text == "Who built the lake house?"


def test_a_follow_up_stays_on_the_subject_too(memory, tmp_path):
    strays = "How did you feel when you met Bob?"
    model = Writer("What is Alice like?", strays, "What makes her laugh?", strays=[strays])
    interview = Interview.start(source(acquaintances(memory), tmp_path, model))
    assert interview is not None
    follow = interview.answered("Kind. Bob adores her.")
    assert follow is not None
    assert follow.text == "What makes her laugh?"


def test_a_model_that_cant_stay_on_the_subject_asks_plainly(memory, tmp_path):
    again = "What is Bob like?"
    model = Writer(ABOUT_BOB, again, strays=[ABOUT_BOB, again])
    ask = source(acquaintances(memory), tmp_path, model).new_subject()
    assert ask is not None
    assert ask.text == TEMPLATE.format("Alice")


# ---------------------------------------------------------------- nothing planted (a question can change a memory)
OPEN = "What do you remember about the lake?"


def lake(memory):
    page(memory, EntityKind.PLACE, "The lake", "We went hiking there with Bob.")


@pytest.mark.parametrize(
    ("question", "detail"),
    [("How was the snorkeling at the lake?", "snorkeling"), ("What did Zanele do at the lake?", "Zanele")],
)
def test_a_question_that_suggests_what_you_never_said_is_sent_back(memory, tmp_path, question, detail):
    lake(memory)
    writer = Writer(question, OPEN, details={question: [detail]})
    assert source(memory, tmp_path, writer).new_subject().text == OPEN
    assert f"never mentioned {detail}" in writer.shown[-1]


@pytest.mark.parametrize(
    ("question", "detail"),
    [("How was the hike at the lake?", "hike"), ("What did Bob do at the lake?", "Bob"), (OPEN, "swimming")],
)
def test_a_detail_from_your_notes_or_that_isnt_in_the_question_is_no_reason_to(memory, tmp_path, question, detail):
    lake(memory)
    writer = Writer(question, details={question: [detail]})
    assert source(memory, tmp_path, writer).new_subject().text == question


def test_what_you_just_answered_can_be_asked_about(memory, tmp_path):
    lake(memory)
    follow_up = "How was the snorkeling?"
    questions = source(memory, tmp_path, Writer(OPEN, follow_up, details={follow_up: ["snorkeling"]}))
    assert questions.follow_up(questions.new_subject(), "We tried snorkeling.").text == follow_up


def test_a_question_yes_or_no_would_answer_is_sent_back(memory, tmp_path):
    lake(memory)
    closed = "Did you like the lake?"
    assert source(memory, tmp_path, Writer(closed, OPEN, closed=[closed])).new_subject().text == OPEN


def test_a_model_that_keeps_suggesting_things_asks_plainly(memory, tmp_path):
    lake(memory)
    planted = {q: ["snorkeling"] for q in ("How was the snorkeling?", "Who went snorkeling?")}
    ask = source(memory, tmp_path, Writer(*planted, details=planted)).new_subject()
    assert ask.text == "Tell me something about The lake."


def test_of_another_page_the_model_reads_only_what_concerns_the_subject(memory, tmp_path):
    model = Writer()
    source(acquaintances(memory), tmp_path, model).new_subject()
    assert "Lives with Alice." in model.shown[0]
    assert "bakes bread" not in model.shown[0]


def test_the_question_bench_shows_what_the_model_would_ask_first(memory):
    page(memory, EntityKind.PLACE, "Florida Keys", "Went in 2019.")
    card(memory, "Sunburn", places=["Florida Keys"])
    card(memory, "Trip journal", summary=LONG)
    written = bench(memory.index, Writer("What did you do there?", "Tell me."), n=2, temperature=0.5)
    assert [(w.title, w.question) for w in written] == [
        ("Florida Keys", "What did you do there?"),
        ("Sunburn", None),
    ]


def test_the_model_may_have_nothing_more_to_ask_but_never_nothing_to_start_with(memory, tmp_path):
    card(memory, "Oregon")
    model = Writer("What brought you to Oregon?", "What was the first spring in Oregon like?")
    questions = source(memory, tmp_path, model)
    asked = questions.new_subject()
    questions.follow_up(asked, "We moved there in spring.")
    opening, follow_up = model.shown
    assert "nothing more worth asking" not in opening
    assert "nothing more worth asking" in follow_up


@pytest.mark.parametrize(
    ("kind", "title", "about"),
    [
        (EntityKind.PLACE, "Oregon", "Oregon"),
        (EntityKind.PLACE, "Oregon", "Oregon (place)"),
        (EntityKind.PERSON, "Alice Reyes", "Alice (person)"),
        (None, "Cardboard castle movie review", "Cardboard castle movie"),
    ],
)
def test_a_question_the_model_says_is_about_the_subject_is_asked_whatever_its_verdict(
    memory, tmp_path, kind, title, about
):
    if kind:
        page(memory, kind, title)
    else:
        card(memory, title)
    question = "What was it like for you?"
    ask = source(memory, tmp_path, Writer(question, strays={question: about})).new_subject()
    assert ask is not None
    assert ask.text == question


@pytest.mark.parametrize("about", ["the person being asked (person)", "Alice Reyes"])
def test_so_is_one_about_you_on_your_own_page(memory, tmp_path, about):
    memory.about_me("Alice Reyes", "laptop")
    question = "What does a good day look like?"
    model = Writer(question, strays={question: about})
    ask = source(memory, tmp_path, model).new_subject()
    assert ask is not None
    assert ask.text == question


def test_a_question_that_says_most_of_a_cards_title_is_about_that_card(memory, tmp_path):
    card(memory, "Bob likes to nap on my keyboard when I'm using my computer")
    question = "What happens when Bob naps on your keyboard while you're using your computer?"
    ask = source(memory, tmp_path, Writer(question, strays={question: "Bob"})).new_subject()
    assert ask is not None
    assert ask.text == question


@pytest.mark.parametrize(("title", "about"), [("Alice", "Alice's parents"), ("Dinner with Bob", "Bob")])
def test_someone_connected_to_the_subject_is_not_the_subject(memory, tmp_path, title, about):
    if title == "Alice":
        page(memory, EntityKind.PERSON, title)
    else:
        card(memory, title)
    question = "What do they do for a living?"
    model = Writer(question, "What do you remember best?", strays={question: about})
    ask = source(memory, tmp_path, model).new_subject()
    assert ask is not None
    assert ask.text == "What do you remember best?"


@pytest.mark.parametrize(
    ("title", "question"),
    [
        ("Oregon", "What does Oregon mean to you?"),
        ("Alice Anne Reyes", "What does Alice mean to you?"),
        ("My book club", "What does the term 'book club' mean to you?"),
    ],
)
def test_what_does_it_mean_to_you_is_asked_openly_instead(memory, tmp_path, title, question):
    card(memory, title)
    ask = source(memory, tmp_path, Writer(question)).new_subject()
    assert ask is not None
    assert ask.text == TEMPLATE.format(title)


@pytest.mark.parametrize(
    "question",
    [
        "What does the lighthouse in Oregon mean to you?",
        "What did Oregon look like to you?",
        "What does moving to Oregon mean to you now that you've lived there a year?",
    ],
)
def test_a_question_that_asks_more_than_that_is_asked(memory, tmp_path, question):
    card(memory, "Oregon")
    ask = source(memory, tmp_path, Writer(question)).new_subject()
    assert ask is not None
    assert ask.text == question
