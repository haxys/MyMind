"""`mymind translate-replies` drafts another language's reply file with the local model, for a person to check."""

import re

import pytest
import yaml

from mymind.nlu.llm import LlmError
from mymind.saying import Replies, replies_for
from mymind.translate import TranslateError, draft_replies


class Translator:
    """A stand-in model that "translates" by marking each sentence, keeping or (if told to) mangling placeholders."""

    def __init__(self, mangle=(), error=False):
        self.mangle = set(mangle)  # sentences whose placeholders it gets wrong, every time
        self.error = error
        self.asked = 0

    def complete_json(self, system, user, schema):
        self.asked += 1
        if self.error:
            raise LlmError("model not running")
        props = schema["properties"]
        if "pairs" in props:
            return {"pairs": [{"first": "ich", "second": "du"}, {"first": "mein", "second": "dein"}]}
        english = re.search(r'English: "(.*)"', user, re.S).group(1)
        text = english if english not in self.mangle else re.sub(r"\{\w+\}", "{x}", english)
        if "forms" in props:
            return {"forms": dict.fromkeys(props["forms"]["required"], f"DE[{text}]")}
        return {"text": f"DE[{text}]"}


def test_a_draft_has_every_reply_with_its_placeholders_and_loads():
    draft = draft_replies("de", Translator())
    german = Replies.from_yaml("de", draft.text, replies_for("en"))
    assert german("saved", title="Arrival.") == "DE[Saved: Arrival.]"
    assert german.count("cards", 1) == "DE[1 cards]"  # the stand-in translates the "other" form for each
    assert draft.to_check == []


def test_plural_forms_follow_the_languages_own_rules():
    entries = yaml.safe_load(draft_replies("pl", Translator()).text)
    assert set(entries["cards"]) == {"one", "few", "many", "other"}  # Polish has four
    assert set(yaml.safe_load(draft_replies("ja", Translator()).text)["cards"]) == {"other"}


def test_a_reply_whose_placeholders_the_model_breaks_stays_english_and_is_listed():
    draft = draft_replies("de", Translator(mangle={"Saved: {title}"}))
    entries = yaml.safe_load(draft.text)
    assert entries["saved"] == "Saved: {title}"
    assert draft.to_check == ["saved"]
    assert "saved" in draft.text.split("\n", 3)[2]  # named in the header, for whoever checks it


def test_first_person_words_are_drafted_too():
    entries = yaml.safe_load(draft_replies("de", Translator()).text)
    assert entries["second_person"] == {"ich": "du", "mein": "dein"}


def test_without_a_model_there_is_no_draft():
    with pytest.raises(TranslateError):
        draft_replies("de", Translator(error=True))


def test_english_and_unknown_languages_are_refused():
    with pytest.raises(TranslateError):
        draft_replies("en", Translator())
    with pytest.raises(TranslateError):
        draft_replies("zz", Translator())
