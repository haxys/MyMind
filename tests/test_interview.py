"""The "ask me a question" interview: starting, skipping, stopping, and ending quietly (design §14, item 9)."""

from datetime import datetime, timedelta, timezone

import pytest

from conftest import FakeLlm
from mymind.assistant import Assistant
from mymind.core.card import CardDraft, EntityKind
from mymind.core.markdown import parse_card
from mymind.core.service import MemoryService
from mymind.interview import Ask, Interview
from mymind.nlu.parser import Parser
from mymind.testdata.seed import FRIEND

SPOKEN = datetime(2026, 12, 19, 10, 0, tzinfo=timezone(timedelta(hours=-5)))
WAIT = timedelta(minutes=2)


class Subjects:
    """A question source with a fixed list of subjects, each with endless follow-ups. A subject that was skipped
    rests: it isn't offered again."""

    def __init__(self, *subjects: str, kind="place"):
        self.subjects = list(subjects)
        self.kind = kind
        self._next = 0

    def new_subject(self, avoid=(), language="en"):
        for _ in range(len(self.subjects)):
            subject = self.subjects[self._next % len(self.subjects)]
            self._next += 1
            if subject not in avoid:
                return Ask(subject, f"Tell me about {subject}.", subject, self.kind, subject)
        return None

    def follow_up(self, asked, answer, language="en"):
        return Ask(asked.subject, f"What else about {asked.subject}?", asked.about, asked.kind, asked.topic)

    def answered(self, asked):
        pass

    def unanswered(self, asked):
        pass

    def rest(self, subject):
        self.subjects.remove(subject)


@pytest.fixture
def memory(vault, tmp_path):
    m = MemoryService(vault, tmp_path / "s", commit_quiet_s=0.2)
    m.scan()
    yield m
    m.close()


def assistant(memory, *subjects, answers=True, kind="place", **details):
    model = FakeLlm({"intent": "remember", "title": "A note", "type": "thought", "when": None, "people": [],
                     "places": [], "tags": [], **details}, answers=answers)  # fmt: skip
    return Assistant(memory, Parser(model), questions=Subjects(*subjects, kind=kind), interview_wait=WAIT)


def the_card(memory, reply):
    return parse_card(memory.vault.read(reply.card))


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
    reply = say(a, "Delete this.", after=timedelta(minutes=1))
    assert reply.text.startswith("Say which note to delete")
    assert reply.asks  # still waiting for the answer
    assert say(a, "skip", after=timedelta(minutes=2, seconds=30)).text == "OK. Tell me about the bakery."


def test_an_answer_is_followed_by_the_next_question(memory):
    a = assistant(memory, "the garden")
    say(a, "Ask me something.")
    reply = say(a, "Mostly roses, and a fig tree by the wall.")
    assert reply.text.endswith("What else about the garden?")
    assert reply.asks


def test_what_the_model_judges_is_not_an_answer_is_handled_as_usual_and_the_question_stays_open(memory):
    a = assistant(memory, "the garden", "the bakery", answers=False)
    say(a, "Ask me something.")
    reply = say(a, "The boiler code is E4.")
    assert reply.text == "Saved: A note."  # an ordinary note
    assert reply.asks
    assert say(a, "skip").text == "OK. Tell me about the bakery."  # still on the garden until now


def test_an_answer_that_starts_like_a_question_is_still_an_answer(memory):
    a = assistant(memory, "the garden")
    say(a, "Ask me something.")
    assert say(a, "When we moved in, it was all weeds.").text.startswith("Saved as your answer about the garden.")


def test_a_question_asked_during_an_interview_is_answered_from_the_vault(memory):
    a = assistant(memory, "the garden")
    say(a, "Ask me something.")
    assert not say(a, "Who made paella?").text.startswith("Saved")


def test_what_the_rules_recognise_is_never_taken_for_an_answer(memory):
    a = assistant(memory, "the garden", "the bakery")
    say(a, "Ask me something.")
    assert say(a, "Delete this.").text.startswith("Say which note to delete")
    assert say(a, "skip").text == "OK. Tell me about the bakery."  # the garden question was still open


@pytest.mark.parametrize("model", ["none", "failing"])
def test_without_a_working_model_what_the_rules_dont_recognise_is_the_answer(memory, model):
    llm = None if model == "none" else FakeLlm(error=True)
    a = Assistant(memory, Parser(llm), questions=Subjects("the garden"), interview_wait=WAIT)
    say(a, "Ask me something.")
    assert say(a, "Mostly roses.").text.endswith("What else about the garden?")


def test_an_answer_goes_on_the_card_it_is_about_in_your_words_with_the_question(memory):
    rel = memory.remember(CardDraft("Saw the northern lights", "Saw the northern lights.", type="event"))[1]
    a = assistant(memory, "Saw the northern lights", kind="card")
    before = memory.index.count()
    say(a, "Ask me something.")
    said = "In Tromsø, the winter before last."
    reply = say(a, said)
    assert reply.text.startswith("Saved as your answer about Saw the northern lights.")
    assert reply.card == rel
    assert memory.index.count() == before  # no new card
    card = the_card(memory, reply)
    assert card.summary == "Saw the northern lights."
    assert "### Tell me about Saw the northern lights." in card.extra
    assert said in card.extra


def test_a_second_answer_follows_the_first_on_the_same_card(memory):
    a = assistant(memory, "the garden")
    say(a, "Ask me something.")
    first = say(a, "Mostly roses.")
    second = say(a, "A fig tree by the wall.")
    assert second.card == first.card
    extra = the_card(memory, second).extra
    assert extra.count("## Interview\n") == 1
    assert extra.index("Mostly roses.") < extra.index("What else about the garden?") < extra.index("A fig tree")


def test_an_answer_about_someone_with_no_page_yet_makes_one_and_one_undo_takes_it_back(memory):
    a = assistant(memory, "Zanele", kind="person")
    say(a, "Ask me something.")
    rel = say(a, "At a film club in our first year of college.").card
    assert memory.index.resolve("Zanele")[0].path == rel
    assert rel.startswith("people/")
    say(a, "undo")
    assert memory.index.resolve("Zanele") == []


def test_people_an_answer_names_are_linked_from_the_card(memory):
    a = assistant(memory, "the garden", people=[FRIEND])
    say(a, "Ask me something.")
    reply = say(a, f"{FRIEND} helped me plant it.")
    assert the_card(memory, reply).meta["people"] == [f"[[{FRIEND}]]"]


def test_undoing_an_answer_leaves_the_rest_of_its_card(memory):
    rel = memory.remember(CardDraft("The garden", "Behind the old house."))[1]
    before = memory.vault.read(rel)
    a = assistant(memory, "The garden", kind="card")
    say(a, "Ask me something.")
    say(a, "Mostly roses.")
    assert say(a, "undo").text.endswith("Tell me about The garden.")
    assert memory.vault.read(rel) == before


def test_an_answer_about_a_card_deleted_meanwhile_is_still_saved(memory):
    rel = memory.remember(CardDraft("The garden", "Behind the old house."))[1]
    a = assistant(memory, "The garden", kind="card")
    say(a, "Ask me something.")
    memory.delete(rel, "delete")
    reply = say(a, "Mostly roses.")
    assert the_card(memory, reply).raw == "Mostly roses."


def test_new_names_in_an_answer_are_offered_pages_before_the_next_question(memory):
    a = assistant(memory, "the garden", people=["Zanele"])
    say(a, "Ask me something.")
    reply = say(a, "Zanele helped me plant the roses.")
    assert reply.text == "Saved as your answer about the garden. Zanele is new. Create a page for them?"
    assert say(a, "yes").text == "Created a page for Zanele. What else about the garden?"


def test_undoing_an_answer_takes_it_back_and_asks_its_question_again(memory):
    a = assistant(memory, "the garden")
    say(a, "Ask me something.")
    rel = say(a, "The boiler code is E4.").card
    reply = say(a, "undo")
    assert reply.text.startswith("Undone:")
    assert reply.text.endswith("Tell me about the garden.")
    assert not memory.vault.abs(rel).exists()


@pytest.mark.parametrize("said", ["That wasn't an answer.", "That's wrong."])
def test_saying_it_wasnt_an_answer_is_undo(memory, said):
    a = assistant(memory, "the garden")
    say(a, "Ask me something.")
    rel = say(a, "The boiler code is E4.").card
    assert say(a, said).text.endswith("Tell me about the garden.")
    assert not memory.vault.abs(rel).exists()


def test_after_the_last_question_it_says_so(memory):
    a = assistant(memory, "the garden")
    say(a, "Ask me something.")
    say(a, "Roses.")
    say(a, "A fig tree.")
    reply = say(a, "That's all.")
    assert reply.text == "Saved as your answer about the garden. That's all I have to ask for now."
    assert not reply.asks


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


def test_the_first_name_of_whoever_is_asked_about_means_them(memory):
    memory.add_entity(EntityKind.PERSON, "Zanele Moyo")
    memory.add_entity(EntityKind.PERSON, "Zanele Dube")
    a = assistant(memory, "Zanele Moyo", kind="person", people=["Zanele"])
    say(a, "Ask me something.")
    reply = say(a, "Zanele and I met at a film club.")
    assert reply.text == "Saved as your answer about Zanele Moyo. What else about Zanele Moyo?"
