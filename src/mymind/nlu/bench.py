"""Benchmark the parser (rules + a model) on realistic utterances: is the intent right, the card type, the names,
the date? And how long does it take? Run it on the server against each candidate model (design §11)."""

from __future__ import annotations

import re
import statistics
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from importlib import resources
from typing import Any

import yaml

from .intents import (
    AddPage,
    Back,
    Confirm,
    Delete,
    Fix,
    Follow,
    Guessed,
    Intent,
    InterviewAnswer,
    Link,
    Open,
    Recall,
    Remember,
    Rename,
    Skip,
    StartInterview,
    StopInterview,
    Undo,
    Unknown,
)
from .parser import Parser
from .registry import Situation
from .when import resolve_when

SPOKEN = datetime(2026, 12, 19, 10, 0, tzinfo=timezone(timedelta(hours=-5)))


def load_cases() -> list[dict[str, Any]]:
    text = resources.files("mymind.testdata").joinpath("parser_cases.yaml").read_text(encoding="utf-8")
    cases: list[dict[str, Any]] = yaml.safe_load(text)
    return cases


def label(intent: Intent) -> str:  # noqa: PLR0911, PLR0912 - one branch per intent
    match intent:
        case Remember():
            return "remember"
        case Recall():
            return "recall"
        case Confirm(yes=yes):
            return "yes" if yes else "no"
        case Open() | Follow() | Back():
            return "open"
        case Link():
            return "link"
        case Delete():
            return "delete"
        case Undo():
            return "undo"
        case AddPage():
            return "page"
        case Rename() | Fix():
            return "correct"
        case InterviewAnswer():
            return "answer"
        case StartInterview() | Skip() | StopInterview():
            return "interview"
        case Guessed(intent=change):
            return label(change)
        case Unknown():
            return "other"


@dataclass
class BenchReport:
    model: str
    cases: int = 0
    intent_right: int = 0
    remember_cases: int = 0
    type_right: int = 0
    when_right: int = 0
    names_tp: int = 0
    names_fp: int = 0
    names_fn: int = 0
    answer_cases: int = 0  # said after an interview question: is it the answer or something else?
    answer_right: int = 0
    latencies_ms: list[float] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    by_language: dict[str, tuple[int, int]] = field(default_factory=dict)  # language -> (intent right, cases)
    by_path: dict[str, tuple[int, int]] = field(default_factory=dict)  # "phrase" or "model" -> (right, cases)

    def _count(self, table: dict[str, tuple[int, int]], key: str, right: bool) -> None:
        got, of = table.get(key, (0, 0))
        table[key] = (got + right, of + 1)

    def breakdown(self) -> str:
        """Intent accuracy by language, and by whether a phrase or the model understood it."""

        def cells(table: dict[str, tuple[int, int]]) -> str:
            return ", ".join(f"{k} {right / n:.0%} ({n})" for k, (right, n) in table.items())

        return f"{'':<28} by language: {cells(self.by_language)}; understood by: {cells(self.by_path)}"

    @property
    def intent_accuracy(self) -> float:
        return self.intent_right / self.cases if self.cases else 0.0

    @property
    def answer_accuracy(self) -> float:
        return self.answer_right / self.answer_cases if self.answer_cases else 0.0

    @property
    def type_accuracy(self) -> float:
        return self.type_right / self.remember_cases if self.remember_cases else 0.0

    @property
    def when_accuracy(self) -> float:
        return self.when_right / self.remember_cases if self.remember_cases else 0.0

    @property
    def name_f1(self) -> float:
        found = 2 * self.names_tp + self.names_fp + self.names_fn
        return 2 * self.names_tp / found if found else 1.0

    def _ms(self, q: float) -> float:
        if not self.latencies_ms:
            return 0.0
        ordered = sorted(self.latencies_ms)
        return ordered[min(len(ordered) - 1, int(q * len(ordered)))]

    def row(self) -> str:
        return (
            f"{self.model:<28} intent {self.intent_accuracy:4.0%}  type {self.type_accuracy:4.0%}  "
            f"when {self.when_accuracy:4.0%}  names F1 {self.name_f1:4.0%}  answers {self.answer_accuracy:4.0%}  "
            f"median {statistics.median(self.latencies_ms or [0]):5.0f} ms  p95 {self._ms(0.95):5.0f} ms"
        )


HEADER = (
    "model                        accuracy (intent, card type, date, names, interview answers) and time per utterance"
)


def _names(values: Any) -> set[str]:
    """Compared without case or a leading "the" ("the office" is the office)."""
    return {re.sub(r"^the\s+", "", str(v).strip().lower()) for v in values or []}


def _options(value: Any) -> list[Any]:
    """A case may accept several answers where either is a fair reading."""
    return value if isinstance(value, list) else [value]


def _score(report: BenchReport, case: dict[str, Any], got: Intent) -> list[str]:
    problems = []
    right = label(got) == case["intent"]
    if right and "about_me" in case and getattr(got, "about_me", False) != case["about_me"]:
        right = False
        problems.append(f"about_me {not case['about_me']} (expected {case['about_me']})")
    if "asked" in case:
        report.answer_cases += 1
        report.answer_right += (label(got) == "answer") == (case["intent"] == "answer")  # taken for one, or not
    if right:
        report.intent_right += 1
    else:
        problems.append(f"intent {label(got)} (expected {case['intent']})")
    if case["intent"] != "remember":
        return problems
    report.remember_cases += 1
    r = got if isinstance(got, Remember) else Remember(text="")
    types = _options(case["type"])
    if r.type in types:
        report.type_right += 1
    else:
        problems.append(f"type {r.type} (expected {case['type']})")
    plan = r.type == "task" or "task" in types  # read both sides the same way
    language = case.get("language", "en")
    got_day = resolve_when(r.when, SPOKEN, future=plan, language=language)
    if any(got_day == resolve_when(w, SPOKEN, future=plan, language=language) for w in _options(case["when"])):
        report.when_right += 1
    else:
        problems.append(f"when {r.when!r} (expected {case['when']!r})")
    want, have = _names([*case["people"], *case["places"]]), _names([*r.people, *r.places])
    report.names_tp += len(want & have)
    report.names_fp += len(have - want)
    report.names_fn += len(want - have)
    if want != have:
        problems.append(f"names {sorted(have)} (expected {sorted(want)})")
    return problems


def run_bench(parser: Parser, cases: list[dict[str, Any]], model: str) -> BenchReport:
    report = BenchReport(model)
    for case in cases:
        language, confirming, asked = case.get("language", "en"), bool(case.get("confirming")), case.get("asked")
        situation = Situation(confirming=confirming, interviewing=asked is not None)
        phrased = asked is None and parser.phrasebook(language).match(case["said"], situation) is not None
        t0 = time.perf_counter()
        got = parser.parse(case["said"], answering=asked, confirming=confirming, language=language)
        report.latencies_ms.append((time.perf_counter() - t0) * 1000)
        report.cases += 1
        right = report.intent_right
        problems = _score(report, case, got)
        report._count(report.by_language, language, report.intent_right > right)
        report._count(report.by_path, "phrase" if phrased else "model", report.intent_right > right)
        if problems:
            label_ = f"[{language}] " if language != "en" else ""
            report.failures.append(f"{label_}{case['said']!r}: {'; '.join(problems)}")
    return report
