"""`mymind translate-replies`: a first draft of another language's reply file, by the local model (design §8.1).

The draft is for someone who speaks the language to check before it's used: a small model's translations are
often stiff and sometimes wrong. Each reply is translated on its own, keeping its {placeholders}; a reply whose
placeholders the model can't keep stays in English and is listed at the top of the file. Plural forms are the ones
the language has (Babel's plural rules), not English's.
"""

from __future__ import annotations

import string
from dataclasses import dataclass, field
from importlib import resources
from typing import Any

import yaml
from babel import Locale, UnknownLocaleError

from .nlu.llm import LlmClient, LlmError
from .saying import ENGLISH

TRIES = 2
TABLES = ("second_person",)

PROMPT = """You translate what a personal memory assistant says aloud into {language}. Translate the English you are
given as a short, natural spoken sentence in {language}, the way a friendly assistant would say it to the person.
Keep every placeholder in curly braces exactly as it is, untranslated (for example {{title}} or {{n}}), and use each
one once. Keep straight quotes around words the person should say, and translate those words too.
Reply with JSON only."""

FORMS_PROMPT = """You translate what a personal memory assistant says aloud into {language}. You are given an English
sentence said with a number {{n}}, and the {language} plural forms to write: for each form, the sentence as said with
a number like the examples given. Keep every placeholder in curly braces exactly as it is, untranslated.
Reply with JSON only."""

PERSON_PROMPT = """In {language}, list the words a person uses about themselves (like English I, me, my, mine,
myself, I'm, I was) with the words used to say the same back to them (you, your, yours, yourself, you're, you were),
in lowercase. Reply with JSON only."""


class TranslateError(Exception):
    """No draft could be made."""


@dataclass
class Draft:
    language: str
    entries: dict[str, Any] = field(default_factory=dict)
    to_check: list[str] = field(default_factory=list)  # left in English: the model broke their placeholders

    @property
    def text(self) -> str:
        name = Locale.parse(self.language).english_name
        check = ", ".join(self.to_check) or "none"
        header = (
            f"# What MyMind says, in {name}: a draft by the local model, to be checked by someone who speaks it.\n"
            f"# Left in English (the model couldn't keep their placeholders): {check}\n"
        )
        return header + yaml.safe_dump(self.entries, allow_unicode=True, sort_keys=False, width=120)


def _fields(text: str) -> set[str]:
    return {name for _, name, _, _ in string.Formatter().parse(text) if name}


def _examples(locale: Locale, tag: str, ordinal: bool) -> list[int]:
    rule = locale.ordinal_form if ordinal else locale.plural_form
    return [n for n in range(200) if rule(n) == tag][:3]


class _Translator:
    def __init__(self, language: str, llm: LlmClient):
        try:
            self.locale = Locale.parse(language)
        except (UnknownLocaleError, ValueError) as e:
            raise TranslateError(f"{language!r} isn't a language code Babel knows (try de, fr, es…)") from e
        self.name = self.locale.english_name
        self.llm = llm

    def _ask(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        try:
            return self.llm.complete_json(system.format(language=self.name), user, schema)
        except LlmError as e:
            raise TranslateError(f"the model didn't answer: {e}") from e

    def sentence(self, english: str) -> str | None:
        schema = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}
        for _ in range(TRIES):
            text = str(self._ask(PROMPT, f'English: "{english}"', schema).get("text", "")).strip()
            if text and _fields(text) == _fields(english):
                return text
        return None

    def forms(self, english: dict[str, str], ordinal: bool) -> dict[str, str] | None:
        rule = self.locale.ordinal_form if ordinal else self.locale.plural_form
        tags = [*sorted(rule.tags), "other"]
        said = english.get("other", next(iter(english.values())))
        examples = "\n".join(f"- {tag}: numbers like {', '.join(map(str, _examples(self.locale, tag, ordinal)))}"
                             for tag in tags)  # fmt: skip
        schema = {
            "type": "object",
            "properties": {
                "forms": {
                    "type": "object",
                    "properties": {tag: {"type": "string"} for tag in tags},
                    "required": tags,
                }
            },
            "required": ["forms"],
        }
        wanted = set().union(*(_fields(f) for f in english.values()))
        for _ in range(TRIES):
            forms = self._ask(FORMS_PROMPT, f'English: "{said}"\nForms:\n{examples}', schema).get("forms") or {}
            out = {tag: str(forms.get(tag, "")).strip() for tag in tags}
            if all(out.values()) and set().union(*(_fields(f) for f in out.values())) == wanted:
                return out
        return None

    def second_person(self) -> dict[str, str]:
        pair = {"type": "object", "properties": {"first": {"type": "string"}, "second": {"type": "string"}}}
        schema = {"type": "object", "properties": {"pairs": {"type": "array", "items": pair}}, "required": ["pairs"]}
        pairs = self._ask(PERSON_PROMPT, "List them.", schema).get("pairs") or []
        return {
            str(p["first"]).lower().strip(): str(p["second"]).strip()
            for p in pairs
            if isinstance(p, dict) and p.get("first") and p.get("second")
        }


def english_entries() -> dict[str, Any]:
    text = resources.files("mymind").joinpath("replies", f"{ENGLISH}.yaml").read_text(encoding="utf-8")
    entries: dict[str, Any] = yaml.safe_load(text)
    return entries


def draft_replies(language: str, llm: LlmClient) -> Draft:
    """Every English reply translated into `language`; raises TranslateError if there's no model or language."""
    if language == ENGLISH:
        raise TranslateError("English is the original: there's nothing to translate")
    translator = _Translator(language, llm)
    draft = Draft(language)
    for key, english in english_entries().items():
        if key in TABLES:
            draft.entries[key] = translator.second_person()
        elif isinstance(english, dict):
            forms = translator.forms(english, ordinal=key == "ordinal")
            draft.entries[key] = forms if forms is not None else english
            if forms is None:
                draft.to_check.append(key)
        else:
            text = translator.sentence(str(english))
            draft.entries[key] = text if text is not None else english
            if text is None:
                draft.to_check.append(key)
    return draft
