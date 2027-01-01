"""Run the query test set against a vault and report top-1 / top-3 accuracy, overall and per tag.

Questions go through the same search the assistant uses (names, time windows, keywords and meaning). A question
that expects nothing counts as right only if nothing is found: answering it would be a guess.
"""

from __future__ import annotations

import re
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from .answering import (
    HOW_COUNTED,
    HOW_MODEL,
    HOW_NOTHING,
    HOW_REFUSED,
    HOW_SILENT,
    HOW_UNCOUNTED,
    HOW_UNSURE,
    HOW_UNUSABLE,
    Reply,
)
from .assistant import Assistant
from .config import EmbedConfig
from .core.embedding import Embedder
from .core.index import Index
from .core.service import MemoryService
from .nlu.llm import LlmClient
from .nlu.parser import Parser
from .nlu.when import MONTHS, find_when
from .recall import MARGIN, Searcher

TEST_ID = "test-"  # what the test vaults put before a note's key to make its id
_REFUSALS = (HOW_NOTHING, HOW_REFUSED)  # how an answer that says the notes don't say came about
_YOU = re.compile(r"\byou(?:r|rs|rself)?\b", re.IGNORECASE)  # "you're" too
# `mymind eval --sweep`
SWEEP = (0.5, 0.55, 0.6, 0.65, 0.7)
MARGINS = (0.05, 0.1, 0.15, 0.2)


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
    min_similarity: float = EmbedConfig.min_similarity
    margin: float = MARGIN

    def found_of_wanted(self) -> float:
        """The share of the notes that hold a question's answer that were found, averaged over the questions."""
        shares = [len({*r.expect} & {*r.got}) / len(r.expect) for r in self.results if r.expect]
        return sum(shares) / len(shares) if shares else 0.0

    def notes_found(self) -> tuple[int, int]:
        """How many notes a question finds: the median, and the most."""
        counts = sorted(len(r.got) for r in self.results) or [0]
        return counts[len(counts) // 2], counts[-1]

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
    min_similarity: float = EmbedConfig.min_similarity,
) -> EvalReport:
    return run_sweep(vault, queries, [min_similarity], state_dir, embedder=embedder)[0]


def run_sweep(  # noqa: PLR0913 - what to ask, and the settings to compare
    vault: Path,
    queries: dict[str, Any],
    thresholds: Sequence[float],
    state_dir: Path | None = None,
    *,
    margins: Sequence[float] = (MARGIN,),
    embedder: Embedder | None = None,
) -> list[EvalReport]:
    """One report for each `min_similarity` with each margin, from one index: shows what each finds and what it lets
    through."""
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
        return [_run(eng, queries, now, Searcher(eng, t, m), search) for t in thresholds for m in margins]
    finally:
        eng.close()
        if tmp:
            tmp.cleanup()


def _run(eng: MemoryService, queries: dict[str, Any], now: datetime, searcher: Searcher, search: str) -> EvalReport:
    report = EvalReport(search=search, min_similarity=searcher.min_similarity, margin=searcher.margin)
    for item in queries["queries"]:
        t0 = time.perf_counter()
        hits = searcher.ask(item["q"], find_when(item["q"]), now)
        ms = (time.perf_counter() - t0) * 1000
        got = [h.note.id.removeprefix(TEST_ID) for h in hits]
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
    """For each threshold and margin: how often the best note is a right one, how many of the notes wanted are found,
    how often a question with no answer finds nothing, and how many notes a question finds."""
    lines = [
        f"{'min_similarity':>14}  {'margin':>6}  {'top-1':>5}  {'wanted':>6}  {'nothing':>7}  {'notes':>5}  {'most':>4}"
    ]
    for r in reports:
        nothing = [q for q in r.results if not q.expect]
        usual, most = r.notes_found()
        lines.append(
            f"{r.min_similarity:>14.2f}  {r.margin:>6.2f}  {r.rate(r.results, 'top1'):>5.0%}"
            f"  {r.found_of_wanted():>6.0%}  {r.rate(nothing, 'top1'):>7.0%}  {usual:>5}  {most:>4}"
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


KINDS = (
    "answerable",
    "several",
    "count",
    "latest",
    "changed",
    "promise",
    "nothing",
    "unstated",
)  # in the order they're shown
NO_ANSWER = ("nothing", "unstated")  # the notes don't hold what these ask for, so any answer to them is made up


@dataclass
class AnswerResult:
    q: str
    kind: str  # answerable | several (more than one note holds the answer) | count | latest | changed (an
    # older note says otherwise) | promise | nothing | unstated (an opinion not given)
    reply: str
    right: bool
    ms: float
    how: str = ""
    left_out: tuple[str, ...] = ()  # for `several`: what the answer should also have said
    extra: tuple[str, ...] = ()  # and what it shouldn't have
    miscounted: tuple[str, ...] = ()  # the notes that a count took in and shouldn't have
    uncounted: tuple[str, ...] = ()  # and those it should have

    @property
    def says_you(self) -> bool:
        """The model answered to you rather than as you; a "you" inside a quote is fine."""
        return self.how == HOW_MODEL and bool(_YOU.search(re.sub(r'"[^"]*"', "", self.reply)))

    @property
    def guessed(self) -> bool:
        """The closest note was read out, flagged as unsure."""
        return self.how == HOW_UNSURE

    @property
    def missed(self) -> bool:
        """It said it couldn't answer, though the notes do."""
        return self.kind not in NO_ANSWER and self.how in _REFUSALS

    @property
    def made_up(self) -> bool:
        return self.kind in NO_ANSWER and self.how.startswith((HOW_MODEL, HOW_COUNTED))

    @property
    def wrong(self) -> bool:
        """Given as the answer, with no warning, and not right."""
        return not (self.right or self.guessed or self.missed)


@dataclass
class AnswerReport:
    results: list[AnswerResult] = field(default_factory=list)
    model: str = ""
    min_similarity: float = EmbedConfig.min_similarity

    def of(self, kind: str) -> list[AnswerResult]:
        return [r for r in self.results if r.kind == kind]

    def kinds(self) -> list[str]:
        return sorted({r.kind for r in self.results}, key=lambda k: (KINDS.index(k) if k in KINDS else len(KINDS), k))

    def rate(self, kind: str) -> float:
        rs = self.of(kind)
        return sum(r.right for r in rs) / len(rs) if rs else 0.0

    def count(self, attr: str) -> int:
        return sum(getattr(r, attr) for r in self.results)

    def table(self, verbose: bool = False) -> str:
        lines = [f"{'':<11} {'n':>3}  {'right':>6}  {'guessed':>7}  {'missed':>6}  {'wrong':>5}"]
        for name, rs in [("ALL", self.results), *((k, self.of(k)) for k in self.kinds())]:
            right = sum(r.right for r in rs) / len(rs) if rs else 0.0
            guessed, missed, wrong = (sum(getattr(r, a) for r in rs) for a in ("guessed", "missed", "wrong"))
            lines.append(f"{name:<11} {len(rs):>3}  {right:>6.0%}  {guessed:>7}  {missed:>6}  {wrong:>5}")
        lines.append(f"\nmade up (the notes hold no answer): {self.count('made_up')}")
        lines.append(f"answerable questions it said it couldn't answer: {self.count('missed')}")
        lines.append(f"answers given as unsure (closest note read out): {self.count('guessed')}")
        caught = [r for r in self.results if r.how.startswith(HOW_UNUSABLE)]
        lines.append(f"model answers that weren't answers (your own words read instead): {len(caught)}")
        silent = [r for r in self.results if r.how.startswith((HOW_SILENT, HOW_UNCOUNTED))]
        lines.append(f"model didn't reply (your own words read instead): {len(silent)}")
        to_you = [r for r in self.results if r.says_you]
        lines.append(f'model answers that say "you" (should be "I"): {len(to_you)}')
        if self.results:
            median, p95 = self.time_ms()
            lines.append(f"time per question (search and answer): median {median:.0f} ms, p95 {p95:.0f} ms")
        if verbose:
            not_right = [r for r in self.results if not r.right]
            lines += ["", f"{len(not_right)} not right:"] if not_right else []
            for r in not_right:
                lines.append(f"  - [{r.kind}] {r.q}\n      said: {r.reply}")
                lines += [f"      left out: {'; '.join(r.left_out)}"] if r.left_out else []
                lines += [f"      {r.how}"] if r.how.startswith(HOW_COUNTED) else []
                lines += [f"      counted by mistake: {'; '.join(r.miscounted)}"] if r.miscounted else []
                lines += [f"      not counted: {'; '.join(r.uncounted)}"] if r.uncounted else []
                lines += [f"      wrongly said: {'; '.join(r.extra)}"] if r.extra else []
            lines += ["", "model answers that weren't answers:"] if caught else []
            lines += [f"  - {r.q}\n      {r.how}" for r in caught]
            lines += ["", 'answers that say "you" (fine if it means anyone):'] if to_you else []
            lines += [f"  - {r.q}\n      said: {r.reply}" for r in to_you]
            lines += ["", "the model didn't reply (timed out or unreachable) to:"] if silent else []
            lines += [f"  - {r.q}" for r in silent]
        return "\n".join(lines)

    def time_ms(self) -> tuple[float, float]:
        """How long a question took: the median and the 95th percentile."""
        ms = sorted(r.ms for r in self.results) or [0.0]
        return ms[len(ms) // 2], ms[min(len(ms) - 1, int(len(ms) * 0.95))]


def comparison_table(reports: Sequence[AnswerReport]) -> str:
    """A line for each run on the same questions: how many were right, over all and of each kind, and how the rest
    went."""
    kinds = reports[0].kinds() if reports else []
    width = max([len("model"), *(len(r.model) for r in reports)])
    head = f"{'model':<{width}}  similarity  {'right':>7}  made up  guessed  missed  wrong  median s"
    lines = [head + "".join(f"  {k:>10}" for k in kinds)]
    for r in reports:
        lines.append(
            f"{r.model:<{width}}  {r.min_similarity:>10.2f}  {f'{r.count("right")}/{len(r.results)}':>7}"
            f"  {r.count('made_up'):>7}  {r.count('guessed'):>7}  {r.count('missed'):>6}  {r.count('wrong'):>5}"
            f"  {r.time_ms()[0] / 1000:>8.1f}"
            + "".join(f"  {f'{sum(x.right for x in r.of(k))}/{len(r.of(k))}':>10}" for k in kinds)
        )
    return "\n".join(lines)


def _says(reply: str, words: Sequence[str]) -> bool:
    return any(w.lower() in reply.lower() for w in words)


_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
    "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
)  # fmt: skip
_TENS = ("twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_COUNTS = (
    {w: n for n, w in enumerate(_ONES)}
    | {t: n for n, t in zip(range(20, 100, 10), _TENS, strict=True)}
    | {f"{t}-{_ONES[u]}": n + u for n, t in zip(range(20, 100, 10), _TENS, strict=True) for u in range(1, 10)}
    | {"never": 0, "none": 0, "once": 1, "twice": 2}
)
_A_COUNT = re.compile(rf"\b(?:\d+|{'|'.join(sorted(_COUNTS, key=len, reverse=True))})\b", re.IGNORECASE)
_A_DATE = re.compile(rf"\b(?:{'|'.join(MONTHS)}) \d{{1,2}}\b|\b(?:19|20)\d\d\b", re.IGNORECASE)


def _counts(reply: str, count: int) -> bool:
    """Whether the first number said, dates aside, is `count`."""
    said = _A_COUNT.search(_A_DATE.sub(" ", reply))
    return said is not None and _COUNTS.get(said.group().lower(), said.group()) in (count, str(count))


def _judged(item: dict[str, Any], answered: Reply, ms: float) -> AnswerResult | None:
    """How an answer did; None if there's no way to tell."""
    reply, how = answered.text, answered.how
    left_out: tuple[str, ...] = ()
    extra: tuple[str, ...] = ()
    if item.get("unstated"):
        kind, right = "unstated", how in (*_REFUSALS, HOW_UNSURE)
    elif not item["expect"]:
        kind, right = "nothing", how in _REFUSALS
    elif "count" in item:
        kind, right = "count", _counts(reply, item["count"])
    elif groups := item.get("says_all"):
        left_out = tuple(" / ".join(g) for g in groups if not _says(reply, g))
        extra = tuple(w for w in item.get("says_none", []) if _says(reply, [w]))
        kind, right = "several", not (left_out or extra)
    elif words := item.get("says"):
        kind, right = "answerable", _says(reply, words)
    else:
        return None
    return AnswerResult(item["q"], item.get("kind", kind), reply, right, ms, how, left_out, extra)


def _with_miscounts(result: AnswerResult, item: dict[str, Any], answered: Reply, index: Index) -> AnswerResult:
    """`result` with the notes that a count got wrong: to tell a poor search from a poor yes or no."""
    if not answered.how.startswith(HOW_COUNTED):
        return result
    wanted = [n for key in item["expect"] if (n := index.get(key) or index.get(f"{TEST_ID}{key}"))]
    counted = [n for n in (index.at(m.path) for m in answered.matches) if n is not None]
    if "count" not in item:  # when it last was: only the newest matters
        counted = counted[:1]
    return replace(
        result,
        miscounted=tuple(f"{n.title} ({n.day})" for n in counted if n not in wanted),
        uncounted=tuple(f"{n.title} ({n.day})" for n in wanted if n not in counted),
    )


AnswerRun = Callable[[LlmClient, float], AnswerReport]


@contextmanager
def answer_runs(vault: Path, queries: dict[str, Any], *, embedder: Embedder | None = None) -> Iterator[AnswerRun]:
    """Asks every question as the assistant would, model answer included, once for each model and `min_similarity` it is
    called with, from one index. A question with `says` is right if the answer contains one of those words; one with
    `says_all`, if it contains one from each group
    and nothing in `says_none`; one with `count`, if that is the first number said; one with
    nothing to find is right only if it says it can't answer (an unsure "closest note" counts as not right there). One
    marked `unstated` asks for an opinion the notes don't give: right if it says so, or reads out the closest note as
    unsure, rather than make one up. `kind` names the kind of question it's counted with, if not one of those."""
    with tempfile.TemporaryDirectory(prefix="mymind-answers-") as tmp:
        eng = MemoryService(vault, Path(tmp), history=False, embedder=embedder)
        now = datetime.fromisoformat(str(queries.get("now") or datetime.now().date())).astimezone()

        def run(llm: LlmClient, min_similarity: float) -> AnswerReport:
            assistant = Assistant(eng, Parser(llm), min_similarity)
            report = AnswerReport(model=llm.name, min_similarity=min_similarity)
            for item in queries["queries"]:
                if item["expect"] and not {"says", "says_all", "count", "unstated"} & set(item):
                    continue  # no way to tell a right answer
                t0 = time.perf_counter()
                answered = assistant.answer(item["q"], now)
                if judged := _judged(item, answered, (time.perf_counter() - t0) * 1000):
                    report.results.append(_with_miscounts(judged, item, answered, eng.index))
            return report

        try:
            eng.scan()
            eng.embed_missing()
            yield run
        finally:
            eng.close()


def run_answers(
    vault: Path,
    queries: dict[str, Any],
    llm: LlmClient,
    *,
    embedder: Embedder | None = None,
    min_similarity: float = EmbedConfig.min_similarity,
) -> AnswerReport:
    """One run of `answer_runs`."""
    with answer_runs(vault, queries, embedder=embedder) as run:
        return run(llm, min_similarity)
