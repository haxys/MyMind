"""The parser benchmark scores what a model gets right, and how fast."""

from conftest import FakeLlm
from mymind.nlu.bench import load_cases, run_bench
from mymind.nlu.parser import Parser
from mymind.testdata.seed import FRIEND

CASES = [
    {
        "said": f"The other day I watched Arrival with {FRIEND}.",
        "intent": "remember",
        "type": "event",
        "when": "the other day",
        "people": [FRIEND],
        "places": [],
    },
    {"said": "Connect Lisbon with Alfama", "intent": "link"},
    {"said": "yes", "intent": "yes"},
]


class ScriptedLlm(FakeLlm):
    """Answers each utterance from a script, like a model that is right (or wrong) about each one."""

    def __init__(self, script):
        super().__init__()
        self.script = script

    def complete_json(self, system, user, schema):
        return self.script.get(user, {"intent": "other"})


RIGHT = {
    f"The other day I watched Arrival with {FRIEND}.": {
        "intent": "remember",
        "title": "Watched Arrival",
        "type": "event",
        "when": "The other day",  # same phrase, different case: same date
        "people": [FRIEND.lower()],
        "places": [],
        "tags": [],
    },
    "Connect Lisbon with Alfama": {"intent": "link", "target": "Alfama"},
}


def test_a_model_that_gets_everything_right_scores_full_marks():
    report = run_bench(Parser(ScriptedLlm(RIGHT)), CASES, "perfect")
    assert report.intent_accuracy == 1.0
    assert report.type_accuracy == 1.0
    assert report.when_accuracy == 1.0
    assert report.name_f1 == 1.0
    assert report.failures == []


def test_mistakes_lower_the_scores_and_are_listed():
    wrong = {
        **RIGHT,
        f"The other day I watched Arrival with {FRIEND}.": {
            **RIGHT[f"The other day I watched Arrival with {FRIEND}."],
            "type": "thought",
            "when": None,
            "people": [FRIEND, "Arrival"],  # a film is not a person
        },
        "Connect Lisbon with Alfama": {"intent": "remember"},
    }
    report = run_bench(Parser(ScriptedLlm(wrong)), CASES, "sloppy")
    assert report.intent_accuracy == 2 / 3
    assert report.type_accuracy == 0.0
    assert report.when_accuracy == 1.0  # the date it left out is recovered from the words actually said
    assert 0 < report.name_f1 < 1
    assert len(report.failures) == 2
    assert "sloppy" in report.row()


def test_the_built_in_cases_are_well_formed():
    cases = load_cases()
    assert len(cases) >= 30
    intents = {c["intent"] for c in cases}
    assert {"remember", "recall", "yes", "no", "other"} <= intents
    for c in cases:
        if c["intent"] == "remember":
            assert {"type", "when", "people", "places"} <= set(c), c["said"]


def test_equivalent_answers_are_not_counted_as_mistakes():
    cases = [
        {
            "said": "Remember to call the dentist on Monday at the office.",
            "intent": "remember",
            "type": ["task", "event"],  # either is a fair reading
            "when": "on Monday",
            "people": [],
            "places": ["the office"],
        }
    ]
    answer = {
        "intent": "remember",
        "title": "Call the dentist",
        "type": "event",
        "when": "on Monday",
        "people": [],
        "places": ["office"],  # same place, without "the"
        "tags": [],
    }
    llm = ScriptedLlm({"call the dentist on Monday at the office.": answer})
    report = run_bench(Parser(llm), cases, "fair")
    assert report.failures == []


INTERVIEW = [
    {"asked": "How did you meet Theo?", "said": "At the climbing gym, years ago.", "intent": "answer"},
    {
        "asked": "How did you meet Theo?",
        "said": "The boiler code is E4.",
        "intent": "remember",
        "type": "fact",
        "when": None,
        "people": [],
        "places": [],
    },
]


def test_telling_interview_answers_from_other_things_is_scored():
    def judged(answers):
        def reply(user):
            return {"answers": answers(user), "intent": "remember", "title": "x", "type": "fact", "when": None,
                    "people": [], "places": [], "tags": []}  # fmt: skip

        return reply

    class Judge(FakeLlm):
        def __init__(self, answers):
            super().__init__()
            self.reply = judged(answers)

        def complete_json(self, system, user, schema):
            return self.reply(user)

    right = run_bench(Parser(Judge(lambda user: "climbing" in user)), INTERVIEW, "right")
    assert right.answer_accuracy == 1.0
    assert right.failures == []
    wrong = run_bench(Parser(Judge(lambda user: True)), INTERVIEW, "takes everything")
    assert wrong.answer_accuracy == 0.5
    assert "answers" in wrong.row()


def test_the_built_in_cases_include_interview_answers():
    cases = [c for c in load_cases() if "asked" in c]
    assert {c["intent"] for c in cases} >= {"answer", "recall", "remember"}


def test_accuracy_is_broken_down_by_language_and_by_who_understood():
    cases = [
        {"said": "Undo.", "intent": "undo"},  # a phrase
        {"said": "Scrap the last thing I did.", "intent": "undo"},  # only the model
        {"said": "Mach das rückgängig.", "intent": "undo", "language": "de"},  # no German phrases: the model
    ]
    script = {"Scrap the last thing I did.": {"intent": "undo"}, "Mach das rückgängig.": {"intent": "other"}}
    report = run_bench(Parser(ScriptedLlm(script)), cases, "scripted")
    assert report.by_language == {"en": (2, 2), "de": (0, 1)}  # (right, cases)
    assert report.by_path == {"phrase": (1, 1), "model": (1, 2)}
    assert "de 0% (1)" in report.breakdown()


def test_a_yes_while_a_question_waits_is_scored_as_one():
    cases = [{"said": "Ja, gerne.", "intent": "yes", "language": "de", "confirming": True}]
    report = run_bench(Parser(ScriptedLlm({"Ja, gerne.": {"intent": "yes_or_no", "choice": "yes"}})), cases, "scripted")
    assert report.intent_accuracy == 1.0


def test_a_no_taken_for_a_yes_is_wrong():
    cases = [{"said": "I'd rather not.", "intent": "no", "confirming": True}]
    report = run_bench(Parser(ScriptedLlm({"I'd rather not.": {"intent": "yes_or_no", "choice": "yes"}})), cases, "x")
    assert report.intent_accuracy == 0.0


def test_a_memory_in_another_language_is_dated_in_it():
    cases = [
        {"said": "Gestern war ich mit Theo klettern.", "language": "de", "intent": "remember", "type": "event",
         "when": "Gestern", "people": ["Theo"], "places": []},
    ]  # fmt: skip
    script = {"Gestern war ich mit Theo klettern.": {"intent": "remember", "type": "event", "when": "gestern",
                                                      "people": ["Theo"], "places": []}}  # fmt: skip
    report = run_bench(Parser(ScriptedLlm(script)), cases, "scripted")
    assert report.when_accuracy == 1.0


def test_the_cases_cover_other_languages():
    languages = {c.get("language", "en") for c in load_cases()}
    assert {"en", "de", "es"} <= languages


def test_a_memory_about_you_must_be_read_as_one():
    cases = [{"said": "I'm allergic to cats.", "intent": "remember", "about_me": True, "type": "fact", "when": None,
              "people": [], "places": []}]  # fmt: skip
    missed = {"I'm allergic to cats.": {"intent": "remember", "type": "fact", "about_me": False}}
    assert run_bench(Parser(ScriptedLlm(missed)), cases, "x").intent_accuracy == 0.0
    got = {"I'm allergic to cats.": {"intent": "remember", "type": "fact", "about_me": True}}
    assert run_bench(Parser(ScriptedLlm(got)), cases, "x").intent_accuracy == 1.0
