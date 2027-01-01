"""Finding the cards a question is about (design §9).

Two searches run side by side: keywords (BM25) and meaning (embeddings). Their rankings are combined with reciprocal
rank fusion, so a card that both find comes first. Names and time phrases in the question narrow the search. If that
leaves nothing, the time is dropped (dates are misremembered), then the places (one may be mentioned only in passing,
"the garage behind the office"), but never the people. Without its place, only cards about no place at all count.
Nothing found is better than a guess. A card found only by meaning must be close enough to the question. One found
by keywords must contain more than half of the question's words (everyday verbs count for less), so sharing "number"
with a card is not enough to answer "what's my passport number?". If the question names someone or somewhere, their
cards are already the evidence, and one shared word is enough, unless it is only an everyday verb. Asking what you
think or feel about them shares no word with the answer ("she's wonderful"), so all that is about them is found.
A question can have several answers ("which films have I seen?"), so every card that passes is found, however many, and
a card a little too far from it to be found alone is found beside one that is close. Words that only ask for a list
("show me all…") aren't searched for.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise

import numpy as np
from rapidfuzz import fuzz

from .config import EmbedConfig
from .core.card import EntityKind
from .core.embedding import EmbedError
from .core.index import Index, KnownEntity, NoteRow, SearchFilters
from .core.naming import norm_key
from .core.service import MemoryService
from .nlu.names import names_in
from .nlu.when import Window, find_when, when_window

log = logging.getLogger(__name__)

RRF_K = 60  # the usual constant: dampens the difference between rank 1 and rank 2
ALL = -1  # no limit: whether a card is found depends on how well it fits, not on how many others do
COVERAGE = 0.5  # a keyword hit must contain more than this share of the question's word weight
# Everyday verbs say little about which card is meant, and their past tense rarely matches ("buy" vs "bought").
LIGHT_WORDS = frozenset(
    [
        "buy",
        "bought",
        "get",
        "got",
        "go",
        "went",
        "make",
        "made",
        "see",
        "saw",
        "seen",
        "say",
        "said",
        "tell",
        "told",
        "give",
        "gave",
        "take",
        "took",
        "put",
        "find",
        "found",
        "use",
        "used",
        "try",
        "tried",
        "start",
        "started",
        "fix",
        "fixed",
        "like",
        "want",
        "need",
        "think",
        "thought",
        "show",
        "showed",
        "meet",
        "met",
        "come",
        "came",
    ]
)
LIGHT_WEIGHT = 0.25
# "List every film I've seen", "show me all…": how the answer is wanted, not what it is about. "List" and the like only
# at the start, and not in "name of…": a shopping list is something to find.
_ASKING = re.compile(
    r"^\W*(?:please\s+)?(?:(?:can|could|would|will)\s+you\s+)?(?:please\s+)?(?:list|show|name|give|find)\b(?!\s+of\b)"
    r"(?:\s+me\b)?|\b(?:all|every|everything)\b",
    re.IGNORECASE,
)
# "Our trip to Lisbon", "the time in Kyoto": how a stay is named, not what its notes say
_STAY = re.compile(r"\b(?:trips?|holidays?|vacations?|visits?|times?|days?|weekends?)\b", re.IGNORECASE)
NEARLY = 0.05  # how far under `min_similarity` a card may be, beside one that is over it
MARGIN = 0.1  # how far behind the closest card another may be: `mymind eval --sweep` shows what each margin finds
LOOSER = 0.15  # how far under `min_similarity` a card may be when each is checked by itself, to be counted
COPY_SCORE = 90  # out of 100: summaries this alike, under the same title, are the same thing written down again
# With only these left beside a name, the question is what you think of them
OPINION_WORDS = frozenset(
    ["think", "thought", "thoughts", "feel", "felt", "feelings", "opinion", "like", "love", "hate"]
)


@dataclass(frozen=True)
class Hit:
    note: NoteRow
    score: float
    keyword_rank: int | None  # 1-based rank in each search, None if that search didn't find it
    meaning_rank: int | None
    similarity: float | None


class Searcher:
    def __init__(
        self, memory: MemoryService, min_similarity: float = EmbedConfig.min_similarity, margin: float = MARGIN
    ):
        """`min_similarity`: how close in meaning the closest card must be; `margin`: how far behind others may be."""
        self.memory = memory
        self.min_similarity = min_similarity
        self.margin = margin

    def ask(
        self, question: str, when: str | None, spoken_at: datetime, limit: int | None = None, language: str = "en"
    ) -> list[Hit]:
        """Every card that may answer `question`, best first (the best `limit`, if given). `when` is its time phrase, as
        spoken."""
        entities = self.memory.index.entities()
        people, places = names_in(question, entities)
        window = when_window(when, spoken_at, language)
        meanings: dict[str, np.ndarray | None] = {}
        for filters in _narrowest_first(people, places, window):
            # Every way of saying a name the search is narrowed to: the cards left all have it, so it tells nothing,
            # and in an embedding it would outweigh the rest ("Andy" makes all her cards look alike). A place it isn't
            # narrowed to stays: cards have to mention it like any other word.
            named = {*filters.people, *filters.places}
            keys = (k for e in entities if e.name in named for k in e.keys)
            words = _ASKING.sub(" ", _without(question, when, *keys))
            if words not in meanings:
                meanings[words] = self._embed(words)
            hits = self._search(words, meanings[words], filters)
            if places and not filters.places:
                somewhere = self._somewhere(entities)
                hits = [h for h in hits if h.note.id not in somewhere]
            if hits:
                return hits[:limit]
        return []

    def about(self, subject: str, spoken_at: datetime, language: str = "en") -> list[NoteRow]:
        """Every note about `subject`, best first, to hear again rather than to answer from: whoever, wherever and
        whenever it names, and among those the ones that fit the rest of it, if any do. Unlike `ask`, what it names is
        never dropped: another place's notes would take you somewhere else."""
        entities = self.memory.index.entities()
        people, places = names_in(subject, entities)
        when = said = find_when(subject, language)
        if not (when or people or places) and (month := find_when(f"in {subject}", language)):
            when, said = month, month.removeprefix("in ")  # "March 2024"
        window = when_window(when, spoken_at, language)
        filters = _narrowest_first(people, places, window)[0]
        keys = (k for e in entities if e.name in {*people, *places} for k in e.keys)
        words = _ASKING.sub(" ", _without(subject, said, *keys))
        if not filters.empty:
            words = _STAY.sub(" ", words)
        hits = self._search(words, self._embed(words), filters) if self.memory.index.terms(words) else []
        notes = [h.note for h in hits] or [r.note for r in self.memory.index.find("", filters, ALL)]
        if not window:
            return notes
        # (the filters also let through what was only written down then)
        return [n for n in notes if n.day and window[0].isoformat() <= n.day <= window[1].isoformat()]

    def gather(self, question: str, event: str, window: Window | None) -> list[Hit]:
        """Every card that may tell of `event` (what `question` counts) having happened within `window`, likeliest
        first: for asking about one at a time, so it finds far more than `ask`. Whom the question names and its time
        are never dropped, and a place is only a word to find: not every card says where it was."""
        index, entities = self.memory.index, self.memory.index.entities()
        people, _ = names_in(question, entities)
        since, until = (window[0].isoformat(), window[1].isoformat()) if window else (None, None)
        filters = SearchFilters(people=people, since=since, until=until)
        words = _without(event, *(k for e in entities if e.name in people for k in e.keys))
        terms = index.terms(words)
        joined = [a + b for a, b in pairwise(terms)]  # "hair cut" is also written "haircut"
        telling = [t for t in (*terms, *joined) if t not in LIGHT_WORDS]
        contains = {i for t in telling for i in index.notes_with(t)}
        by_words = [r.note for r in index.find(" ".join([words, *joined]), filters, ALL) if r.note.id in contains]
        similarity = self._similarities(self._embed(words), filters)
        near = sorted(
            (i for i, sim in similarity.items() if sim >= self.min_similarity - LOOSER), key=lambda i: -similarity[i]
        )
        by_meaning = [n for n in map(index.get, near) if n is not None]
        rest = [r.note for r in index.find("", filters, ALL)] if people else []  # "rang her" shares no word with it
        word_rank = {n.id: i for i, n in enumerate(by_words, 1)}
        meaning_rank = {n.id: i for i, n in enumerate(by_meaning, 1)}
        hits = [
            Hit(
                note=n,
                score=_fused(word_rank.get(i), meaning_rank.get(i)),
                keyword_rank=word_rank.get(i),
                meaning_rank=meaning_rank.get(i),
                similarity=similarity.get(i),
            )
            for i, n in {n.id: n for n in (*by_words, *by_meaning, *rest)}.items()
            if window is None or (n.day and str(since) <= n.day <= str(until))  # not just written down then
        ]
        return sorted(hits, key=lambda h: -h.score)

    def _somewhere(self, entities: list[KnownEntity]) -> set[str]:
        """The cards about a place. When a question's place turns up nothing, these aren't its answer: those about that
        place were just ruled out (its name alone makes them look close), and the rest are about somewhere else."""
        places = tuple(e.name for e in entities if e.kind == EntityKind.PLACE)
        return {r.note.id for r in self.memory.index.find("", SearchFilters(places=places), limit=ALL)}

    def _embed(self, question: str) -> np.ndarray | None:
        embedder = self.memory.embedder
        if embedder is None:
            return None
        try:
            return np.asarray(embedder.embed([question], query=True)[0], dtype=np.float32)
        except EmbedError as e:
            log.warning("searching by keyword only: %s", e)
            return None

    def _search(self, words: str, meaning: np.ndarray | None, filters: SearchFilters) -> list[Hit]:
        asked = set(self.memory.index.terms(words))
        if (filters.people or filters.places) and asked and asked <= OPINION_WORDS:
            return self._opinions(words, meaning, filters)
        # a memory beats a page that merely shares a word ("Sam: book club" for "what book did Sam recommend?")
        by_words = _cards_first(self._by_words(words, filters))
        similarity = self._similarities(meaning, filters)  # every candidate's, so keyword hits get one too
        by_meaning = _cards_first(self._closest(similarity))
        rows = {n.id: n for n in by_words} | {n.id: n for n in by_meaning}
        word_rank = {n.id: i for i, n in enumerate(by_words, 1)}
        meaning_rank = {n.id: i for i, n in enumerate(by_meaning, 1)}
        hits = [
            Hit(
                note=rows[i],
                score=_fused(word_rank.get(i), meaning_rank.get(i)),
                keyword_rank=word_rank.get(i),
                meaning_rank=meaning_rank.get(i),
                similarity=similarity.get(i),
            )
            for i in rows
        ]
        # found equally well, a memory comes before a page
        hits.sort(key=lambda h: (_is_bio(h.note), -h.score, h.note.is_page, h.note.occurred or ""))
        return hits

    def _opinions(self, words: str, meaning: np.ndarray | None, filters: SearchFilters) -> list[Hit]:
        """What may say what you think of whoever or wherever `filters` names: their own page, then the cards that use
        the question's words, then the rest, closest in meaning first (or newest, without the embedding model)."""
        index = self.memory.index
        similarity = self._similarities(meaning, filters)
        closest = (index.get(i) for i in sorted(similarity, key=lambda i: -similarity[i]))
        said = [r.note for r in index.find(words, filters, ALL)]
        newest = [r.note for r in index.find("", filters, ALL)]
        notes = {n.id: n for n in (*said, *closest, *newest) if n is not None and can_answer(n)}
        named = {*filters.people, *filters.places}
        best = sorted(notes.values(), key=lambda n: not (n.is_page and n.title in named))
        return [Hit(n, 1 / (RRF_K + i), i, None, similarity.get(n.id)) for i, n in enumerate(best, 1)]

    def _by_words(self, words: str, filters: SearchFilters) -> list[NoteRow]:
        index = self.memory.index
        found = [r.note for r in index.find(words, filters, ALL) if can_answer(r.note)]
        weights = _weights(index, words)
        if not weights:  # "what did I do yesterday?", "what happened in Lisbon?": the name or date is the question
            return [r.note for r in index.find("", filters, ALL) if can_answer(r.note)]
        # narrowed to a name, one shared word will do, but an everyday verb alone ("say") is no evidence
        needed = LIGHT_WEIGHT if filters.people or filters.places else COVERAGE * sum(weights.values())
        contains = {t: index.notes_with(t) for t in weights}
        return [n for n in found if sum(w for t, w in weights.items() if n.id in contains[t]) > needed]

    def _similarities(self, meaning: np.ndarray | None, filters: SearchFilters) -> dict[str, float]:
        """How close each embedded card that passes `filters` is to the question (cosine, -1 to 1)."""
        if meaning is None:
            return {}
        stored = self.memory.index.vectors(filters)
        if not stored:
            return {}
        matrix = np.stack([np.frombuffer(blob, dtype=np.float32) for _, blob in stored])
        if matrix.shape[1] != meaning.shape[0]:
            log.warning("stored vectors don't match the model's; re-embedding is needed")
            return {}
        sims = matrix @ (meaning / (np.linalg.norm(meaning) or 1.0))
        closest: dict[str, float] = {}  # a card is as close as its closest passage
        for (note_id, _), sim in zip(stored, sims, strict=True):
            closest[note_id] = max(float(sim), closest.get(note_id, -1.0))
        return closest

    def _closest(self, similarity: dict[str, float]) -> list[NoteRow]:
        """The cards close enough to the question by meaning alone, closest first: the closest, if it's over the
        cutoff, and those nearly as close as it is. Every card in a vault is a little like any question, so what is far
        behind a clear match is only noise."""
        near = sorted(
            (i for i, sim in similarity.items() if sim >= self.min_similarity - NEARLY), key=lambda i: -similarity[i]
        )
        notes = [n for n in map(self.memory.index.get, near) if n is not None and can_answer(n)]
        if not notes or (best := similarity[notes[0].id]) < self.min_similarity:
            return []
        return [n for n in notes if similarity[n.id] >= best - self.margin]


def asks_opinion(index: Index, question: str) -> bool:
    """Whether it may ask what you think or feel, going by its words."""
    return not OPINION_WORDS.isdisjoint(index.terms(question))


def is_copy(a: NoteRow, b: NoteRow) -> bool:
    """Whether two cards say the same thing, give or take a word."""
    return norm_key(a.title) == norm_key(b.title) and fuzz.ratio(norm_key(a.summary), norm_key(b.summary)) >= COPY_SCORE


def _fused(*ranks: int | None) -> float:
    return sum(1 / (RRF_K + r) for r in ranks if r)


def _cards_first(notes: list[NoteRow]) -> list[NoteRow]:
    return sorted(notes, key=_is_bio)  # stable: each keeps its order


def _is_bio(note: NoteRow) -> bool:
    """A page with only a line or two about who or what it is. With sections of its own (what you answered about
    someone, say) it holds memories, and ranks like any card."""
    return note.is_page and not note.sections.strip()


def can_answer(note: NoteRow) -> bool:
    """A card, or a page with something written on it: a page that is only a name holds no answer."""
    return not note.is_page or bool(note.text)


def _weights(index: Index, words: str) -> dict[str, float]:
    """How much each word of the question tells: everyday verbs less than the rest."""
    return {t: LIGHT_WEIGHT if t in LIGHT_WORDS else 1.0 for t in index.terms(words)}


def _without(question: str, *phrases: str | None) -> str:
    """The question without phrases that aren't what a card is about: its time phrase, names it is narrowed to."""
    for phrase in sorted(filter(None, phrases), key=len, reverse=True):
        question = re.sub(rf"(?<!\w){re.escape(phrase)}(?!\w)", " ", question, flags=re.IGNORECASE)
    return question


def _narrowest_first(people: tuple[str, ...], places: tuple[str, ...], window: Window | None) -> list[SearchFilters]:
    since, until = (window[0].isoformat(), window[1].isoformat()) if window else (None, None)
    # People are never dropped: their names matched the vault exactly, so the question is about them, and anyone else's
    # card would be a wrong answer.
    tries = [
        SearchFilters(people=people, places=places, since=since, until=until),
        SearchFilters(people=people, places=places),  # the time was misheard or misremembered
        SearchFilters(people=people, since=since, until=until),  # the place was mentioned in passing
        SearchFilters(people=people),
    ]
    return list(dict.fromkeys(tries))
