"""Rule-based parsing: the common phrasings, recognised instantly and without a model (design §8, tier 0)."""

from __future__ import annotations

import re
from collections.abc import Callable

from .intents import (
    AddPage,
    Back,
    Confirm,
    Fix,
    Follow,
    IAm,
    Intent,
    Link,
    NotAnAnswer,
    Open,
    Recall,
    Remember,
    Rename,
    Skip,
    StartInterview,
    StopInterview,
    Undo,
    Wrong,
)

_REMEMBER = re.compile(
    r"^(?:please\s+)?(?:remember|make a note|note|jot down|write down)"
    r"(?:\s+(?:that|this|to))?\s*[:,]?\s+(?P<text>\S.*)$",
    re.IGNORECASE | re.DOTALL,
)
_YES = {"yes", "yeah", "yep", "yup", "sure", "correct", "ok", "okay", "go ahead", "do it", "please do", "yes please"}
_NO = {"no", "nope", "nah", "no thanks", "cancel", "never mind", "nevermind", "don't", "do not"}
# While a yes or no waits, a reply that starts with one of these answers it ("Yes, please." "No, not now.")
_LEADING = re.compile(r"^(?:(?P<yes>yes|yeah|yep|yup|sure)|(?P<no>no|nope|nah))\b(?!')", re.IGNORECASE)
_QUESTION = re.compile(
    r"^(?:what|who|when|where|which|why|how|did i|do i|have i|was i|find|search|tell me)\b", re.IGNORECASE
)
_REMINDS = re.compile(r"^(?:that|this|it) reminds me\b", re.IGNORECASE)
_LINK = re.compile(
    r"^link (?:this|that|it)(?:\s+(?:to|with))?\s+(?P<target>\S.*?)"
    r"(?:\s*,?\s+(?:because|as|since)\s+(?P<reason>\S.*?))?[.!?]*$",
    re.IGNORECASE,
)
_IDEA = re.compile(r"^idea\s*[:,]\s*(?P<text>\S.*)$", re.IGNORECASE | re.DOTALL)
_OPEN = re.compile(r"^(?:open|show me|show)\s+(?P<target>\S.*?)[.!?]*$", re.IGNORECASE)
_FOLLOW = re.compile(r"^follow(?:\s+the\s+link\s+to)?\s+(?P<target>\S.*?)[.!?]*$", re.IGNORECASE)
_RENAME = re.compile(
    r"^(?:no,?\s+)?(?:call it|rename it(?:\s+to)?|change the title to|title it)\s+(?P<title>\S.*?)[.!]*$", re.IGNORECASE
)
_FIX = re.compile(
    r"^(?:no,?\s+)?(?:(?:that|it) was|i said)\s+(?P<right>\S.*?),?\s+not\s+(?P<wrong>\S.*?)[.!]*$", re.IGNORECASE
)
_ADD_PAGE = re.compile(
    r"^(?:please\s+)?(?:add|create|make)\s+(?:a\s+)?(?:new\s+)?"
    r"(?:(?P<kind>person|place|project|topic)\s+(?:named|called)|page\s+(?:for|about|called|named))\s+"
    r"(?P<name>\S.*?)(?P<me>,?\s+(?:that|who)(?:'s|\s+is)\s+me)?(?:,?\s+please)?[.!]*$",
    re.IGNORECASE,
)
_I_AM = re.compile(r"^(?i:my name is|my name's|call me)\s+(?P<name>[A-Z][\w'-]*(?:\s+[A-Z][\w'-]*){0,2})[.!]*$")
_WRONG = re.compile(
    r"^(?:no,?\s+)?(?:that's|that is|that was|it's|it is)\s+(?:wrong|not right|incorrect)\b", re.IGNORECASE
)
_UNDO = re.compile(r"^undo(?:\s+that)?$", re.IGNORECASE)
_BACK = re.compile(r"^(?:go\s+)?back$", re.IGNORECASE)
_INTERVIEW = re.compile(
    r"^(?:(?:please|can you|could you|will you|would you)\s+)?"
    r"(?:ask me (?:something|anything|a question|some questions|questions)|interview me)(?:\s+please)?$",
    re.IGNORECASE,
)
_NOT_AN_ANSWER = re.compile(r"^(?:that|it)(?: was|'s| is)(?: not|n't) an answer$", re.IGNORECASE)
_SKIP = {"skip", "skip it", "skip that", "skip this one", "next", "next question", "next one", "pass"}
_STOP = {"stop", "stop asking", "stop the interview", "that's enough", "that's enough for now", "enough",
         "enough for now", "not now", "not right now"}  # fmt: skip


def _bare(text: str) -> str:
    return re.sub(r"[.!?,]+$", "", text.strip().replace("\u2019", "'")).strip().lower()


# (test on (said, bare), intent), tried in order
_FIXED: list[tuple[Callable[[str, str], object], Intent]] = [
    (lambda _said, bare: bare in _YES, Confirm(yes=True)),
    (lambda _said, bare: bare in _NO, Confirm(yes=False)),
    (lambda _said, bare: _UNDO.match(bare), Undo()),
    (lambda _said, bare: _BACK.match(bare), Back()),
    (lambda _said, bare: _INTERVIEW.match(bare), StartInterview()),
    (lambda _said, bare: bare in _SKIP, Skip()),
    (lambda _said, bare: _NOT_AN_ANSWER.match(bare), NotAnAnswer()),
    (lambda _said, bare: bare in _STOP, StopInterview()),
]


def summary_of(said: str) -> str:
    """A card's summary from what was said: your own words, without "remember that" or "idea:"."""
    text = said.strip()
    if m := _REMEMBER.match(text) or _IDEA.match(text):
        text = m.group("text").strip()
    return text[:1].upper() + text[1:]


def parse_rules(text: str, *, confirming: bool = False) -> Intent | None:  # noqa: PLR0911, PLR0912 - one return per rule
    """The intent if a rule recognises it, else None (the model decides). `confirming`: a yes or no is waiting."""
    said = text.strip()
    if m := _REMEMBER.match(said):
        return Remember(text=m.group("text").strip())
    if m := _IDEA.match(said):
        return Remember(text=m.group("text").strip(), type="idea")
    bare = _bare(said)
    if (intent := next((i for test, i in _FIXED if test(said, bare)), None)) is not None:
        return intent
    if m := _ADD_PAGE.match(said):
        if m.group("me"):
            return AddPage(m.group("name").strip(), "person", me=True)
        return AddPage(m.group("name").strip(), (m.group("kind") or "").lower() or None)
    if m := _I_AM.match(said):
        return IAm(m.group("name"))
    if _WRONG.match(said):
        return Wrong()
    if m := _RENAME.match(said):
        return Rename(m.group("title").strip())
    if m := _FIX.match(said):
        return Fix(wrong=m.group("wrong").strip(), right=m.group("right").strip())
    if _REMINDS.match(said):
        return Remember(text=said, link_to_focus=True, link_reason="reminded me")
    if m := _LINK.match(said):
        return Link(m.group("target").strip(), (m.group("reason") or "").strip() or None)
    if m := _FOLLOW.match(said):
        return Follow(m.group("target").strip())
    if m := _OPEN.match(said):
        return Open(m.group("target").strip())
    if confirming and (m := _LEADING.match(said)):
        return Confirm(yes=bool(m.group("yes")))
    if _QUESTION.match(said) or said.endswith("?"):
        return Recall(question=said)
    return None
