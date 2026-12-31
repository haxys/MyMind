"""Parsing an utterance: rules first, the model when rules can't tell, and graceful fallback without a model."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import ClassVar

import pytest

from conftest import FakeLlm
from mymind.nlu.intents import Confirm, Recall, Remember, Unknown
from mymind.nlu.llm import LlmError, OpenAICompatClient
from mymind.nlu.parser import Parser
from mymind.testdata.seed import FRIEND

MOVIE = {
    "intent": "remember",
    "title": f"Watched Arrival with {FRIEND}",
    "type": "event",
    "when": "the other day",
    "people": [FRIEND],
    "places": [],
    "tags": ["movie"],
}


def test_the_model_reads_an_utterance_the_rules_cannot():
    p = Parser(FakeLlm(MOVIE))
    intent = p.parse(f"The other day I watched Arrival with {FRIEND}.")
    assert intent == Remember(
        text=f"The other day I watched Arrival with {FRIEND}.",
        title=f"Watched Arrival with {FRIEND}",
        type="event",
        when="the other day",
        people=(FRIEND,),
        tags=("movie",),
    )


def test_a_rule_match_is_still_enriched_by_the_model():
    llm = FakeLlm({**MOVIE, "title": "Sam recommended Piranesi", "type": "recommendation", "people": ["Sam"]})
    intent = Parser(llm).parse("Remember that Sam recommended the book Piranesi.")
    assert isinstance(intent, Remember)
    assert intent.text == "Sam recommended the book Piranesi."  # the rule's text, not the model's
    assert intent.title == "Sam recommended Piranesi"
    assert intent.people == ("Sam",)


def test_yes_and_no_never_wait_for_the_model():
    llm = FakeLlm(MOVIE)
    assert Parser(llm).parse("yes") == Confirm(yes=True)
    assert llm.asked == []


def test_the_model_keeps_that_reminds_me_linked():
    llm = FakeLlm({"intent": "remember", "title": "Lost in Alfama", "type": "event", "people": [], "places": []})
    intent = Parser(llm).parse("That reminds me of getting lost in Alfama")
    assert intent.title == "Lost in Alfama"
    assert intent.link_to_focus


def test_a_question_the_rules_miss_is_recall_from_the_model():
    said = f"Lisbon, the trip with {FRIEND}"
    assert Parser(FakeLlm({"intent": "recall"})).parse(said) == Recall(question=said)


def test_questions_never_wait_for_the_model_and_keep_their_time_phrase():
    llm = FakeLlm(MOVIE)
    said = f"What movie did I watch with {FRIEND} the other day?"
    assert Parser(llm).parse(said) == Recall(question=said, when="the other day")
    assert llm.asked == []


def test_chit_chat_is_unknown():
    assert Parser(FakeLlm({"intent": "other"})).parse("hmm, let me think") == Unknown("hmm, let me think")


def test_without_a_model_rules_still_work_and_the_rest_is_unknown():
    p = Parser(None)
    assert p.parse("Remember that the spare key is under the pot.") == Remember(text="the spare key is under the pot.")
    assert p.parse("The other day I watched Arrival.") == Unknown("The other day I watched Arrival.")


def test_a_model_failure_falls_back_instead_of_failing():
    p = Parser(FakeLlm(error=True))
    assert p.parse("Remember that the spare key is under the pot.") == Remember(text="the spare key is under the pot.")
    assert p.parse("The other day I watched Arrival.") == Unknown("The other day I watched Arrival.")


def test_sloppy_model_output_is_cleaned_up():
    messy = {
        "intent": "remember",
        "title": "  Watched Arrival.  ",
        "type": "movie night",  # not a card type
        "when": "",
        "people": [FRIEND, "", 7, FRIEND.lower()],
        "tags": "movie",  # not a list
    }
    intent = Parser(FakeLlm(messy)).parse(f"I watched Arrival with {FRIEND}")
    assert intent == Remember(text=f"I watched Arrival with {FRIEND}", title="Watched Arrival", people=(FRIEND,))


# ---------------------------------------------------------------- the HTTP client, against a stand-in server


class _Handler(BaseHTTPRequestHandler):
    """Ollama's OpenAI-compatible endpoint. A thinking model thinks unless told not to, and with too few tokens left
    over its answer comes back empty."""

    reply: ClassVar[dict | str] = {}
    status = 200
    thinks = False
    slow_s = 0.0  # before it answers, as when the model has to load first
    received: ClassVar[list[dict]] = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.received.append({"path": self.path, "body": body})
        time.sleep(self.slow_s)
        content = self.reply if isinstance(self.reply, str) else json.dumps(self.reply)
        message, finish = {"content": content}, "stop"
        if self.thinks and body.get("reasoning_effort") != "none":
            message, finish = {"content": "", "reasoning": "Thinking Process: ..."}, "length"
        payload = json.dumps({"choices": [{"message": message, "finish_reason": finish}]}).encode()
        self.send_response(self.status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


@pytest.fixture
def llm_server():
    _Handler.received = []
    _Handler.status, _Handler.thinks, _Handler.slow_s = 200, False, 0.0
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()


def test_client_asks_for_schema_constrained_json(llm_server):
    _Handler.reply = MOVIE
    client = OpenAICompatClient(llm_server, "qwen2.5:7b-instruct")
    schema = {"type": "object"}
    assert client.complete_json("system prompt", "utterance", schema) == MOVIE
    sent = _Handler.received[0]
    assert sent["path"] == "/v1/chat/completions"
    assert sent["body"]["model"] == "qwen2.5:7b-instruct"
    assert sent["body"]["response_format"]["json_schema"]["schema"] == schema
    assert sent["body"]["temperature"] == 0


def test_client_sends_the_temperature_asked_for(llm_server):
    _Handler.reply = MOVIE
    OpenAICompatClient(llm_server, "m").complete_json("s", "u", {}, temperature=0.5)
    assert _Handler.received[0]["body"]["temperature"] == 0.5


def test_a_thinking_model_answers_instead_of_thinking(llm_server):
    _Handler.reply, _Handler.thinks = MOVIE, True
    assert OpenAICompatClient(llm_server, "qwen3.5:2b").complete_json("s", "u", {}) == MOVIE


@pytest.mark.parametrize("written", ['{"found": true, "answer": "Oakland."', '{"found": true, "answer": "Oakland.",'])
def test_a_reply_that_trails_off_into_blank_lines_is_stopped_and_read(llm_server, written):
    _Handler.reply = written + "\n" * 380  # as Gemma 4 did, until it ran out of tokens
    reply = OpenAICompatClient(llm_server, "gemma4:e4b").complete_json("s", "u", {})
    assert reply == {"found": True, "answer": "Oakland."}
    assert any(stop in "\n" * 10 for stop in _Handler.received[0]["body"]["stop"])  # so it doesn't write them all


def test_a_reply_cut_off_in_the_middle_of_a_word_is_a_failure(llm_server):
    _Handler.reply = '{"found": true, "answer": "Oak'
    with pytest.raises(LlmError):
        OpenAICompatClient(llm_server, "m").complete_json("s", "u", {})


def test_an_empty_answer_says_so(llm_server):
    _Handler.reply = ""
    with pytest.raises(LlmError, match="empty answer"):
        OpenAICompatClient(llm_server, "m").complete_json("s", "u", {})


@pytest.mark.parametrize(("status", "reply"), [(500, {}), (200, "not json")])
def test_client_reports_failures_as_one_error_type(llm_server, status, reply):
    _Handler.status, _Handler.reply = status, reply
    with pytest.raises(LlmError):
        OpenAICompatClient(llm_server, "m").complete_json("s", "u", {})


def test_client_reports_an_unreachable_server():
    with pytest.raises(LlmError):
        OpenAICompatClient("http://127.0.0.1:9/v1", "m", timeout_s=1).complete_json("s", "u", {})


def test_a_model_that_is_too_slow_is_not_called_unreachable(llm_server):
    _Handler.slow_s = 0.5
    with pytest.raises(LlmError, match=r"no answer within 0\.1 s"):
        OpenAICompatClient(llm_server, "m", timeout_s=0.1).complete_json("s", "u", {})


def test_what_a_rule_knows_for_sure_is_kept_over_the_model():
    llm = FakeLlm({**MOVIE, "title": "Voice note app", "type": "thought", "people": []})
    intent = Parser(llm).parse("Idea: a voice note app that links memories together.")
    assert isinstance(intent, Remember)
    assert intent.type == "idea"
    assert intent.title == "Voice note app"


def test_a_time_phrase_that_was_never_said_is_dropped():
    llm = FakeLlm({**MOVIE, "title": "Sam recommended Piranesi", "when": "the other day", "people": ["Sam"]})
    intent = Parser(llm).parse("Remember that Sam recommended the book Piranesi.")
    assert isinstance(intent, Remember)
    assert intent.when is None


def test_a_reworded_time_phrase_falls_back_to_the_words_actually_said():
    llm = FakeLlm({**MOVIE, "when": "this Friday", "people": ["Jon"], "places": []})
    intent = Parser(llm).parse("Jon's band plays at the Blue Door on Friday.")
    assert isinstance(intent, Remember)
    assert intent.when == "on Friday"


def test_names_that_were_never_said_are_dropped():
    llm = FakeLlm({**MOVIE, "people": [FRIEND, "Denis Villeneuve"], "places": ["the cinema"]})
    intent = Parser(llm).parse(f"The other day I watched Arrival with {FRIEND}.")
    assert isinstance(intent, Remember)
    assert intent.people == (FRIEND,)
    assert intent.places == ()


def test_without_a_model_the_time_phrase_still_comes_from_the_words():
    intent = Parser(None).parse("Remember that yesterday I had coffee with Theo.")
    assert isinstance(intent, Remember)
    assert intent.when == "yesterday"


def test_a_named_event_is_kept_and_an_ordinary_one_is_not():
    said = "Theo and I had our first date at Burning Man."
    llm = FakeLlm({**MOVIE, "people": ["Theo"], "events": ["Burning Man", "first date", "Pride"]})
    intent = Parser(llm).parse(said)
    assert isinstance(intent, Remember)
    assert intent.events == ("Burning Man",)  # said, and as a name


NAP = "Bob likes to nap on my keyboard when I'm using my computer"


class Titler:
    """A model that gives a memory `title`, and shortens it to `shorter` when asked for only a title."""

    name = "titler"

    def __init__(self, title, shorter):
        self.title, self.shorter = title, shorter

    def complete_json(self, system, user, schema, temperature=0.0):
        if set(schema["properties"]) == {"title"}:
            if self.shorter is None:
                raise LlmError("gone")
            return {"title": self.shorter}
        return {"intent": "remember", "title": self.title, "type": "fact"}


@pytest.mark.parametrize("said", [f"Remember {NAP}.", f"{NAP}."])
def test_a_title_as_long_as_the_sentence_is_shortened(said):
    assert Parser(Titler(NAP, "Bob naps on my keyboard.")).parse(said).title == "Bob naps on my keyboard"


@pytest.mark.parametrize("shorter", [None, "", NAP, f"Note: {NAP}", "Cats are great"])
def test_a_long_title_stays_if_the_model_cant_shorten_it(shorter):
    assert Parser(Titler(NAP, shorter)).parse(f"Remember {NAP}.").title == NAP


def test_a_short_title_is_kept_as_it_is():
    assert Parser(Titler("Bob naps on my keyboard", "Bob naps")).parse(f"Remember {NAP}.").title == (
        "Bob naps on my keyboard"
    )
