""" "Don't bring this up": replays and interviews leave a note alone, while a question still finds it."""

from datetime import datetime, timedelta, timezone

import pytest

from conftest import FakeLlm
from mymind.assistant import Assistant
from mymind.core.card import CardDraft, EntityKind
from mymind.core.markdown import split_frontmatter
from mymind.core.service import MemoryService
from mymind.nlu.parser import Parser
from mymind.questions import ModelQuestions, VaultQuestions, ranked, topic_of

NOW = datetime(2026, 12, 19, 10, 0, tzinfo=timezone(timedelta(hours=-5)))


@pytest.fixture
def memory(tmp_path):
    m = MemoryService(tmp_path / "vault", tmp_path / "s", commit_quiet_s=60)
    yield m
    m.close()


@pytest.fixture
def llm():
    return FakeLlm({"intent": "other"})


@pytest.fixture
def say(memory, llm, tmp_path):
    gaps = VaultQuestions(memory.index, tmp_path / "asked.json", now=lambda: NOW)
    a = Assistant(memory, Parser(llm), questions=gaps)
    return lambda text, after=timedelta(0): a.handle(text, "air", NOW + after)


def note(memory, title, *, places=(), people=(), day="2024-05-01", type="event", occurred="same"):
    text = f"{title} went on for hours."
    draft = CardDraft(title, text, text, type, day if occurred == "same" else occurred, places=list(places),
                      people=list(people))  # fmt: skip
    return memory.remember(draft, datetime.fromisoformat(f"{day}T18:00:00-05:00"))[1]


@pytest.fixture
def cork(memory):
    return [
        note(memory, t, places=["Cork"], day=d)
        for t, d in (("The ferry", "2024-05-01"), ("The quarrel", "2024-05-02"), ("The regatta", "2024-05-03"))
    ]


def marked(memory, rel):
    return split_frontmatter(memory.vault.read(rel))[0].get("bring_up") is False


def replayed(say, place="Cork"):
    texts = [say(f"Take me back to {place}.")]
    while texts[-1].asks:
        texts.append(say("next"))
    return " ".join(t.text for t in texts)


# ---------------------------------------------------------------- by voice
def test_during_a_replay_this_is_the_note_just_read(memory, cork, say):
    say("Take me back to Cork.")
    say("next")
    reply = say("Don't bring this up.")
    assert reply.text == "OK, I won't bring up The quarrel. You can still ask about it. Next?"
    assert reply.asks
    assert [marked(memory, rel) for rel in cork] == [False, True, False]
    assert "regatta" in say("next").text


def test_a_replay_skips_it_and_a_question_still_finds_it(cork, say):
    say("Don't bring up the quarrel.")
    assert "quarrel" not in replayed(say)
    assert "quarrel" in say("Who was in the quarrel?").text


def test_it_can_be_undone(memory, cork, say):
    say("Don't bring up the quarrel again, please.")
    assert say("Undo.").text == "Undone: not bringing up The quarrel."
    assert "quarrel" in replayed(say)


def test_right_after_an_answer_this_is_the_note_it_came_from(memory, cork, say):
    card = say("Who was in the quarrel?").card
    say("Never bring that up again.", after=timedelta(minutes=1))
    assert marked(memory, card)


def test_long_after_it_this_could_be_anything_so_it_asks(memory, cork, say):
    say("Who was in the quarrel?")
    reply = say("Don't bring this up.", after=timedelta(hours=8))
    assert reply.text == "Say which note, by what it's about."
    assert not any(marked(memory, rel) for rel in cork)


def test_a_note_that_only_seems_to_be_meant_is_asked_about_first(memory, cork, say):
    reply = say("Don't bring up the long quarrel in Cork.")
    assert reply.text == "Stop bringing up The quarrel?"
    assert not marked(memory, cork[1])
    say("yes")
    assert marked(memory, cork[1])


def test_no_leaves_it(memory, cork, say):
    say("Don't bring up the long quarrel in Cork.")
    assert say("no").text == "OK, I left it."
    assert not marked(memory, cork[1])


def test_on_the_models_word_alone_it_asks_first(memory, cork, say, llm):
    llm.answer = {"intent": "keep_quiet", "target": "The quarrel"}
    assert say("I could do without hearing about The quarrel").asks
    assert not marked(memory, cork[1])


def test_something_unknown_is_not_found(say):
    assert "couldn't find" in say("Don't bring up the zebra spreadsheet.").text


@pytest.mark.parametrize("has_page", [True, False])
def test_someone_kept_quiet_takes_the_notes_about_them_along(memory, say, has_page):
    if has_page:
        memory.add_entity(EntityKind.PERSON, "Zanele")
    note(memory, "The picnic", places=["Cork"], people=["Zanele"])
    note(memory, "The storm", places=["Cork"])
    assert say("Don't bring up Zanele.").text.startswith("OK, I won't bring up Zanele, or notes about Zanele.")
    texts = replayed(say)
    assert "picnic" not in texts
    assert "storm" in texts


def test_your_own_page_kept_quiet_does_not_silence_everything(memory, say):
    memory.set_me("Zanele")
    note(memory, "The picnic", places=["Cork"], people=["Zanele"])
    memory.bring_up("people/Zanele.md", False)
    assert "picnic" in replayed(say)


def test_a_line_added_by_hand_works_too(memory, cork, say):
    path = memory.vault.abs(cork[1])
    path.write_text(path.read_text(encoding="utf-8").replace("---\n", "---\nbring_up: false\n", 1), encoding="utf-8")
    memory.on_file_changed(path)
    assert "quarrel" not in replayed(say)


def test_it_can_be_brought_up_again(memory, cork, say):
    memory.bring_up(cork[1], False)
    memory.bring_up(cork[1], True)
    assert "bring_up" not in memory.vault.read(cork[1])
    assert "quarrel" in replayed(say)


# ---------------------------------------------------------------- interviews
def test_an_interview_never_asks_about_it(memory, tmp_path):
    quiet = note(memory, "The quarrel", occurred=None)
    note(memory, "The regatta", occurred=None)
    memory.bring_up(quiet, False)
    assert [c.note.title for c in ranked(memory.index)] == ["The regatta"]
    gaps = VaultQuestions(memory.index, tmp_path / "asked.json", now=lambda: NOW)
    ask = gaps.new_subject()
    assert ask.about == "The regatta"
    assert gaps.new_subject(avoid=[ask.subject]) is None


def test_the_model_is_not_shown_it_when_it_asks_about_something_else(memory):
    memory.add_entity(EntityKind.PLACE, "Cork")
    quiet = note(memory, "The quarrel", places=["Cork"])
    memory.bring_up(quiet, False)
    (cork,) = ranked(memory.index)
    assert "quarrel" not in str(topic_of(memory.index, cork)).lower()


def test_during_an_interview_this_is_what_it_asks_about(memory, say):
    for title in ("Lunch", "Coffee"):
        note(memory, title, people=["Zanele"])
    for title in ("Climbing", "Dinner"):
        note(memory, title, people=["Theo"])
    assert say("Ask me something.").text == "How did you meet Theo?"
    reply = say("Don't bring this up.")
    assert reply.text.startswith("OK, I won't bring up Theo, or notes about Theo.")
    assert reply.text.endswith("How did you meet Zanele?")
    assert reply.asks
    assert marked(memory, "people/Theo.md")


def test_nothing_left_to_ask_means_an_empty_interview(memory, tmp_path):
    memory.bring_up(note(memory, "The quarrel"), False)
    gaps = VaultQuestions(memory.index, tmp_path / "asked.json", now=lambda: NOW)
    assert ModelQuestions(memory.index, gaps, FakeLlm).new_subject() is None
