"""The "ask me a question" interview: starting, skipping, stopping, and ending quietly (design §14, item 9)."""

from datetime import datetime, timedelta, timezone

import pytest

from conftest import FakeLlm
from mymind.assistant import Assistant
from mymind.core.service import MemoryService
from mymind.interview import Ask, Interview
from mymind.nlu.parser import Parser

SPOKEN = datetime(2026, 12, 19, 10, 0, tzinfo=timezone(timedelta(hours=-5)))
WAIT = timedelta(minutes=2)


class Subjects:
    """A question source with a fixed list of subjects, each with endless follow-ups. A subject that was skipped
    rests: it isn't offered again."""

    def __init__(self, *subjects: str):
        self.subjects = list(subjects)
        self._next = 0

    def new_subject(self, avoid=()):
        for _ in range(len(self.subjects)):
            subject = self.subjects[self._next % len(self.subjects)]
            self._next += 1
            if subject not in avoid:
                return Ask(subject, f"Tell me about {subject}.")
        return None

    def follow_up(self, asked, answer):
        return Ask(asked.subject, f"What else about {asked.subject}?")

    def answered(self, asked):
        pass

    def rest(self, subject):
        self.subjects.remove(subject)


@pytest.fixture
def memory(vault, tmp_path):
    m = MemoryService(vault, tmp_path / "s", commit_quiet_s=0.2)
    m.scan()
    yield m
    m.close()


def assistant(memory, *subjects):
    llm = FakeLlm({"intent": "remember", "title": "A note", "type": "thought", "when": None, "people": [],
                   "places": [], "tags": []})  # fmt: skip
    return Assistant(memory, Parser(llm), questions=Subjects(*subjects), interview_wait=WAIT)


def say(a, text, after=timedelta(0), device="air"):
    return a.handle(text, device=device, spoken_at=SPOKEN + after)


# ------------------------------------------------------------ through the assistant


def test_asking_for_it_starts_with_a_question_and_waits_for_the_answer(memory):
    reply = say(assistant(memory, "the garden"), "Ask me something.")
    assert reply.text == "Tell me about the garden."
    assert reply.asks
    assert reply.waits_s == WAIT.total_seconds()  # how long the tray shows it's waiting


def test_with_nothing_to_ask_it_says_so_and_no_interview_starts(memory):
    a = assistant(memory)
    reply = say(a, "Interview me.")
    assert reply.text == "I don't have anything to ask right now."
    assert not reply.asks
    assert say(a, "skip").text == "There's no question to skip."


def test_asking_again_repeats_the_open_question(memory):
    a = assistant(memory, "the garden", "the bakery")
    say(a, "Ask me something.")
    assert say(a, "Ask me a question.").text == "Tell me about the garden."


def test_skip_moves_to_another_subject_and_the_skipped_one_rests(memory):
    a = assistant(memory, "the garden", "the bakery")
    say(a, "Ask me something.")
    assert say(a, "Skip.").text == "OK. Tell me about the bakery."
    assert say(a, "Next.").text == "That's all I have to ask for now."
    reply = say(a, "Ask me something.")
    assert reply.text == "I don't have anything to ask right now."  # both rest


def test_stop_ends_it(memory):
    a = assistant(memory, "the garden")
    say(a, "Ask me something.")
    reply = say(a, "That's enough.")
    assert reply.text == "OK."
    assert not reply.asks
    assert say(a, "skip").text == "There's no question to skip."


def test_stop_without_an_interview_does_nothing(memory):
    reply = say(assistant(memory, "the garden"), "Not now.")
    assert reply.text == "OK."
    assert not reply.asks


def test_skip_answers_no_while_a_name_waits_for_a_yes_or_no(memory):
    llm = FakeLlm({"intent": "remember", "title": "Coffee with Zanele", "type": "event", "when": None,
                   "people": ["Zanele"], "places": [], "tags": []})  # fmt: skip
    a = Assistant(memory, Parser(llm), questions=Subjects("the garden"), interview_wait=WAIT)
    say(a, "Remember I had coffee with Zanele.")
    assert say(a, "skip").text == "OK, no page."
    assert memory.index.resolve("Zanele") == []


def test_something_else_said_is_handled_as_usual_and_the_question_stays_open(memory):
    a = assistant(memory, "the garden", "the bakery")
    say(a, "Ask me something.")
    reply = say(a, "Back.", after=timedelta(minutes=1))
    assert reply.text == "There's nothing to go back to."
    assert reply.asks  # still waiting for the answer
    assert say(a, "skip", after=timedelta(minutes=2, seconds=30)).text == "OK. Tell me about the bakery."


def test_with_no_reply_for_a_while_it_ends_quietly(memory):
    a = assistant(memory, "the garden", "the bakery")
    say(a, "Ask me something.")
    assert say(a, "skip", after=WAIT + timedelta(seconds=1)).text == "There's no question to skip."


def test_each_device_has_its_own_interview(memory):
    a = assistant(memory, "the garden", "the bakery")
    say(a, "Ask me something.")
    assert say(a, "skip", device="desktop").text == "There's no question to skip."
    assert say(a, "skip").text == "OK. Tell me about the bakery."


def test_without_a_question_source_there_is_nothing_to_ask(memory):
    a = Assistant(memory, Parser(None))
    assert say(a, "Ask me something.").text == "I don't have anything to ask right now."


# ------------------------------------------------------------ the interview itself


def test_after_an_answer_it_asks_two_follow_ups_then_moves_on():
    interview = Interview.start(Subjects("the garden", "the bakery"))
    assert interview is not None
    assert interview.question.text == "Tell me about the garden."
    assert interview.answered("Roses, mostly.").text == "What else about the garden?"
    assert interview.answered("And a fig tree.").text == "What else about the garden?"
    assert interview.answered("That's it.").text == "Tell me about the bakery."


def test_a_finished_subject_is_not_asked_about_again_in_the_same_interview():
    interview = Interview.start(Subjects("the garden"))
    assert interview is not None
    interview.answered("Roses, mostly.")
    interview.answered("And a fig tree.")
    assert interview.answered("That's it.") is None  # nothing left to ask
