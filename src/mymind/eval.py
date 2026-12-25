"""Run the query test set against a vault and report top-1 / top-3 accuracy, overall and per tag.

Questions go through the same search the assistant uses (names, time windows, keywords and meaning). A question
that expects nothing counts as right only if nothing is found: answering it would be a guess.
"""

from __future__ import annotations

import re
import tempfile
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from .answering import HOW_MODEL, HOW_NOTHING, HOW_REFUSED, HOW_SILENT, HOW_UNSURE, HOW_UNUSABLE
from .assistant import Assistant
from .core.embedding import Embedder
from .core.service import MemoryService
from .nlu.llm import LlmClient
from .nlu.parser import Parser
from .nlu.when import find_when
from .recall import Searcher

_REFUSALS = (HOW_NOTHING, HOW_REFUSED)  # how an answer that says the notes don't say came about
_YOU = re.compile(r"\byou(?:r|rs|rself)?\b", re.IGNORECASE)  # "you're" too
SWEEP = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8)  # `mymind eval --sweep`


@dataclass
class QueryResult:
    q: str
    expect: list[str]
    tags: list[str]
    got: list[str]
    titles: list[str]
    ms: float
    similarities: list[float | None] = field(default_factory=list)  # by meaning; None if found by keywords only

    @property
    def top1(self) -> bool:
        if not self.expect:
            return not self.got
        return bool(self.got) and self.got[0] in self.expect

    @property
    def top3(self) -> bool:
        if not self.expect:
            return not self.got
        return any(g in self.expect for g in self.got[:3])


@dataclass
class EvalReport:
    results: list[QueryResult] = field(default_factory=list)
    search: str = "keywords only"
    min_similarity: float = 0.6

    def rate(self, rs: list[QueryResult], attr: str) -> float:
        return sum(getattr(r, attr) for r in rs) / len(rs) if rs else 0.0

    def by_tag(self) -> dict[str, list[QueryResult]]:
        d: dict[str, list[QueryResult]] = defaultdict(list)
        for r in self.results:
            for t in r.tags:
                d[t].append(r)
        return dict(sorted(d.items()))

    def table(self, verbose: bool = False) -> str:
        rs = self.results
        lines = [
            f"{'':<10} {'n':>3}  {'top-1':>6}  {'top-3':>6}",
            f"{'ALL':<10} {len(rs):>3}  {self.rate(rs, 'top1'):>6.0%}  {self.rate(rs, 'top3'):>6.0%}",
        ]
        for tag, trs in self.by_tag().items():
            lines.append(f"{tag:<10} {len(trs):>3}  {self.rate(trs, 'top1'):>6.0%}  {self.rate(trs, 'top3'):>6.0%}")
        ms = sorted(r.ms for r in rs)
        if ms:
            lines.append(f"\nlatency: median {ms[len(ms) // 2]:.1f} ms, max {ms[-1]:.1f} ms")
        misses = [r for r in rs if not r.top3]
        if verbose and misses:
            lines.append("\nmissed (not in top 3):")
            for r in misses:
                found = zip(r.titles[:3], r.similarities or [None] * 3, strict=False)
                got = "; ".join(t + (f" ({sim:.2f})" if sim is not None else "") for t, sim in found) or "(nothing)"
                lines.append(f"  - {r.q}\n      expected {', '.join(r.expect) or 'nothing'}; got: {got}")
        return "\n".join(lines)


def load_queries(path: Path | None = None) -> dict[str, Any]:
    if path:
        text = Path(path).read_text(encoding="utf-8")
    else:
        text = resources.files("mymind.testdata").joinpath("queries.yaml").read_text(encoding="utf-8")
    data: dict[str, Any] = yaml.safe_load(text)
    return data


def run_eval(
    vault: Path,
    queries: dict[str, Any],
    state_dir: Path | None = None,
    *,
    embedder: Embedder | None = None,
    min_similarity: float = 0.6,
) -> EvalReport:
    return run_sweep(vault, queries, [min_similarity], state_dir, embedder=embedder)[0]


def run_sweep(
    vault: Path,
    queries: dict[str, Any],
    thresholds: Sequence[float],
    state_dir: Path | None = None,
    *,
    embedder: Embedder | None = None,
) -> list[EvalReport]:
    """One report per `min_similarity`, from one index: shows what each threshold finds and what it lets through."""
    tmp = None
    if state_dir is None:
        tmp = tempfile.TemporaryDirectory(prefix="mymind-eval-")
        state_dir = Path(tmp.name)
    cached = _Remembering(embedder) if embedder else None
    eng = MemoryService(vault, state_dir, history=False, embedder=cached)
    now = datetime.fromisoformat(str(queries.get("now") or datetime.now().date())).astimezone()
    try:
        eng.scan()
        eng.embed_missing()
        search = "keywords only"
        if embedder is not None:
            search = (
                f"keywords + meaning ({embedder.name})"
                if not eng.index.unembedded_count()
                else f"keywords only: {embedder.name} not reachable (is it pulled?)"
            )
        return [_run(eng, queries, now, t, search) for t in thresholds]
    finally:
        eng.close()
        if tmp:
            tmp.cleanup()


def _run(eng: MemoryService, queries: dict[str, Any], now: datetime, threshold: float, search: str) -> EvalReport:
    report = EvalReport(search=search, min_similarity=threshold)
    searcher = Searcher(eng, threshold)
    for item in queries["queries"]:
        t0 = time.perf_counter()
        hits = searcher.ask(item["q"], find_when(item["q"]), now, limit=3)
        ms = (time.perf_counter() - t0) * 1000
        got = [h.note.id.removeprefix("test-") for h in hits]
        report.results.append(
            QueryResult(
                item["q"],
                item["expect"],
                item.get("tags", []),
                got,
                [h.note.title for h in hits],
                ms,
                [h.similarity for h in hits],
            )
        )
    return report


def sweep_table(reports: list[EvalReport]) -> str:
    """Top-1 overall, for questions that need meaning, and for questions with no answer, per threshold."""
    lines = [f"{'min_similarity':>14}  {'all':>5}  {'semantic':>8}  {'nothing':>7}"]
    for r in reports:
        tags = r.by_tag()
        semantic, nothing = tags.get("semantic", []), tags.get("nothing", [])
        lines.append(
            f"{r.min_similarity:>14.2f}  {r.rate(r.results, 'top1'):>5.0%}"
            f"  {r.rate(semantic, 'top1'):>8.0%}  {r.rate(nothing, 'top1'):>7.0%}"
        )
    return "\n".join(lines)


class _Remembering:
    """Embeds each question once, however many thresholds are tried."""

    def __init__(self, inner: Embedder):
        self.inner = inner
        self.name = inner.name
        self._seen: dict[str, list[float]] = {}

    def embed(self, texts: list[str], *, query: bool = False) -> list[list[float]]:
        if not query:
            return self.inner.embed(texts)
        missing = [t for t in texts if t not in self._seen]
        if missing:
            self._seen.update(zip(missing, self.inner.embed(missing, query=True), strict=True))
        return [self._seen[t] for t in texts]


# ---------------------------------------------------------------- answers: retrieval plus the model's answer


@dataclass
class AnswerResult:
    q: str
    kind: str  # answerable | several (more than one note holds the answer) | nothing | unstated (an opinion not given)
    reply: str
    right: bool
    ms: float
    how: str = ""
    left_out: tuple[str, ...] = ()  # for `several`: what the answer should also have said

    @property
    def says_you(self) -> bool:
        """The model answered to you rather than as you; a "you" inside a quote is fine."""
        return self.how == HOW_MODEL and bool(_YOU.search(re.sub(r'"[^"]*"', "", self.reply)))


@dataclass
class AnswerReport:
    results: list[AnswerResult] = field(default_factory=list)

    def rate(self, kind: str) -> float:
        rs = [r for r in self.results if r.kind == kind]
        return sum(r.right for r in rs) / len(rs) if rs else 0.0

    def table(self, verbose: bool = False) -> str:
        lines = [f"{'':<11} {'n':>3}  {'right':>6}"]
        for kind in ("answerable", "several", "nothing", "unstated"):
            n = sum(r.kind == kind for r in self.results)
            lines.append(f"{kind:<11} {n:>3}  {self.rate(kind):>6.0%}")
        refused = sum(r.kind in ("answerable", "several") and r.how in _REFUSALS for r in self.results)
        unsure = sum(r.how == HOW_UNSURE for r in self.results)
        lines.append(f"\nanswerable questions it said it couldn't answer: {refused}")
        lines.append(f"answers given as unsure (closest note read out): {unsure}")
        caught = [r for r in self.results if r.how.startswith(HOW_UNUSABLE)]
        lines.append(f"model answers that weren't answers (your own words read instead): {len(caught)}")
        silent = [r for r in self.results if r.how.startswith(HOW_SILENT)]
        lines.append(f"model didn't reply (your own words read instead): {len(silent)}")
        to_you = [r for r in self.results if r.says_you]
        lines.append(f'model answers that say "you" (should be "I"): {len(to_you)}')
        ms = sorted(r.ms for r in self.results)
        if ms:
            p95 = ms[min(len(ms) - 1, int(len(ms) * 0.95))]
            lines.append(f"time per question (search and answer): median {ms[len(ms) // 2]:.0f} ms, p95 {p95:.0f} ms")
        if verbose:
            wrong = [r for r in self.results if not r.right]
            lines += ["", f"{len(wrong)} wrong:"] if wrong else []
            for r in wrong:
                lines.append(f"  - [{r.kind}] {r.q}\n      said: {r.reply}")
                lines += [f"      left out: {'; '.join(r.left_out)}"] if r.left_out else []
            lines += ["", "model answers that weren't answers:"] if caught else []
            lines += [f"  - {r.q}\n      {r.how}" for r in caught]
            lines += ["", 'answers that say "you" (fine if it means anyone):'] if to_you else []
            lines += [f"  - {r.q}\n      said: {r.reply}" for r in to_you]
            lines += ["", "the model didn't reply (timed out or unreachable) to:"] if silent else []
            lines += [f"  - {r.q}" for r in silent]
        return "\n".join(lines)


def _says(reply: str, words: Sequence[str]) -> bool:
    return any(w.lower() in reply.lower() for w in words)


def run_answers(
    vault: Path,
    queries: dict[str, Any],
    llm: LlmClient,
    *,
    embedder: Embedder | None = None,
    min_similarity: float = 0.6,
) -> AnswerReport:
    """Ask each question as the assistant would, model answer included. A question with `says` is right if the answer
    contains one of those words; one with `says_all`, if it contains one from each group; one with nothing to find is
    right only if it says it can't answer (an unsure "closest note" counts as wrong there). One marked `unstated` asks
    for an opinion the notes don't give: right if it says so, or reads out the closest note as unsure, rather than
    make one up."""
    with tempfile.TemporaryDirectory(prefix="mymind-answers-") as tmp:
        eng = MemoryService(vault, Path(tmp), history=False, embedder=embedder)
        try:
            eng.scan()
            eng.embed_missing()
            assistant = Assistant(eng, Parser(llm), min_similarity)
            now = datetime.fromisoformat(str(queries.get("now") or datetime.now().date())).astimezone()
            report = AnswerReport()
            for item in queries["queries"]:
                unstated = item.get("unstated", False)
                if item["expect"] and not (item.get("says") or item.get("says_all") or unstated):
                    continue  # no way to tell a right answer
                t0 = time.perf_counter()
                answered = assistant.answer(item["q"], now)
                ms = (time.perf_counter() - t0) * 1000
                reply = answered.text
                if unstated:
                    right = answered.how in (*_REFUSALS, HOW_UNSURE)
                    report.results.append(AnswerResult(item["q"], "unstated", reply, right, ms, answered.how))
                elif groups := item.get("says_all"):
                    left_out = tuple(" / ".join(g) for g in groups if not _says(reply, g))
                    result = AnswerResult(item["q"], "several", reply, not left_out, ms, answered.how, left_out)
                    report.results.append(result)
                elif item["expect"]:
                    right = _says(reply, item["says"])
                    report.results.append(AnswerResult(item["q"], "answerable", reply, right, ms, answered.how))
                else:
                    result = AnswerResult(item["q"], "nothing", reply, answered.how in _REFUSALS, ms, answered.how)
                    report.results.append(result)
            return report
        finally:
            eng.close()
