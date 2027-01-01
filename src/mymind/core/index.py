"""SQLite index over the vault. Derived data only: delete it and rebuild with `mymind reindex`.

Every query is static SQL with bound parameters; optional filters use `(? IS NULL OR …)` and lists are
passed as JSON arrays (`json_each`), so no SQL text is ever assembled at runtime.
"""

from __future__ import annotations

import json
import logging
import math
import re
import sqlite3
import threading
from array import array
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

from .card import DONE, DUE, ENTITY_FOLDERS, Card, EntityKind, TaskState
from .naming import norm_key
from .passages import passages
from .stopwords import STOPWORDS

log = logging.getLogger(__name__)

SCHEMA_VERSION = "8"
ENTITY_TYPES = tuple(k.value for k in EntityKind)

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS notes(
    id TEXT PRIMARY KEY, path TEXT UNIQUE NOT NULL, title TEXT NOT NULL, type TEXT NOT NULL,
    created TEXT, occurred TEXT, summary TEXT, raw TEXT, sections TEXT, mtime REAL, hash TEXT,
    dated INTEGER NOT NULL,  -- the note says when it happened (else `occurred` is when it was written)
    task TEXT, due TEXT, done TEXT,  -- a task's state (TaskState), the day it's due and the day it was done
    me INTEGER NOT NULL DEFAULT 0,  -- a person page marked `me: true`: the person using MyMind
    quiet INTEGER NOT NULL DEFAULT 0  -- marked `bring_up: false`: replays and interviews leave it alone
);
CREATE INDEX IF NOT EXISTS notes_occurred ON notes(occurred);
CREATE TABLE IF NOT EXISTS note_keys(note_id TEXT NOT NULL, key TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS note_keys_key ON note_keys(key);
CREATE INDEX IF NOT EXISTS note_keys_note ON note_keys(note_id);
CREATE TABLE IF NOT EXISTS note_entities(note_id TEXT NOT NULL, kind TEXT NOT NULL, name TEXT NOT NULL,
                                         key TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS note_entities_key ON note_entities(key);
CREATE INDEX IF NOT EXISTS note_entities_note ON note_entities(note_id);
CREATE TABLE IF NOT EXISTS links(src_id TEXT NOT NULL, target TEXT NOT NULL, target_key TEXT NOT NULL,
                                 reason TEXT, kind TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS links_src ON links(src_id);
CREATE INDEX IF NOT EXISTS links_target ON links(target_key);
CREATE TABLE IF NOT EXISTS note_vec(note_id TEXT NOT NULL, part INTEGER NOT NULL, vec BLOB NOT NULL,
                                    PRIMARY KEY(note_id, part));  -- one per passage: float32, unit length
CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
    note_id UNINDEXED, title, summary, raw, extra, sections, tokenize='porter unicode61 remove_diacritics 2'
);
"""
TABLES = ("notes", "note_keys", "note_entities", "links", "notes_fts", "note_vec", "meta")

# Filters shared by every search. Parameters: type, type, people-json, people-json, places-json, places-json,
# then since, until three times. A date window matches when it happened or when it was written down.
_FILTERS = """
    (? IS NULL OR n.type = ?)
    AND (? IS NULL OR n.id IN (SELECT note_id FROM note_entities
                               WHERE kind = 'person' AND key IN (SELECT value FROM json_each(?)))
                   OR (n.type = 'person' AND n.id IN (SELECT note_id FROM note_keys
                                                      WHERE key IN (SELECT value FROM json_each(?)))))
    AND (? IS NULL OR n.id IN (SELECT note_id FROM note_entities
                               WHERE kind = 'place' AND key IN (SELECT value FROM json_each(?)))
                   OR (n.type = 'place' AND n.id IN (SELECT note_id FROM note_keys
                                                     WHERE key IN (SELECT value FROM json_each(?)))))
    AND ((? IS NULL AND ? IS NULL)
         OR n.occurred BETWEEN coalesce(?, '0000') AND coalesce(?, '9999')
         OR substr(n.created, 1, 10) BETWEEN coalesce(?, '0000') AND coalesce(?, '9999'))
"""
# bm25 column weights: note_id, title, summary, raw, extra, sections. Built from constants only, hence the noqa.
_KEYWORD_SQL = (
    "SELECT n.*, bm25(notes_fts, 0.0, 6.0, 3.0, 1.5, 2.5, 2.0) AS score,"  # noqa: S608
    " snippet(notes_fts, -1, '[', ']', '…', 12) AS snip"
    " FROM notes_fts JOIN notes n ON n.id = notes_fts.note_id"
    " WHERE notes_fts MATCH ? AND" + _FILTERS + " ORDER BY score LIMIT ?"
)
_VECTOR_SQL = (
    "SELECT v.note_id, v.vec FROM note_vec v JOIN notes n ON n.id = v.note_id WHERE" + _FILTERS  # noqa: S608
)
# Notes still to be embedded: every kind, pages for people, places and projects included.
_UNEMBEDDED_SQL = (
    "SELECT id, title, summary, raw, sections FROM notes WHERE id NOT IN (SELECT note_id FROM note_vec) LIMIT ?"
)
RECENT_DAYS = 30  # a mention this old counts half as much as one from today
EMBED_CHARS = 2000  # of a card's text in one vector: enough for a passage's gist
_FILTER_ONLY_SQL = "SELECT n.* FROM notes n WHERE" + _FILTERS + " ORDER BY n.occurred DESC LIMIT ?"  # noqa: S608
_RECENT_SQL = (
    "SELECT * FROM notes WHERE (? IS NULL OR type = ?)"
    " ORDER BY coalesce(occurred, substr(created, 1, 10), '') DESC, title LIMIT ?"
)

TOKEN_RE = re.compile(r"\w+", re.UNICODE)  # like the full-text index: "Theo's" is "theo" and "s"


def vector_blob(vector: Iterable[float]) -> bytes:
    """A vector as stored: float32, scaled to unit length so a dot product is the cosine similarity."""
    values = list(vector)
    length = math.sqrt(sum(x * x for x in values)) or 1.0
    return array("f", (x / length for x in values)).tobytes()


def _iso_date(value: Any) -> str | None:
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    m = re.match(r"(\d{4}-\d{2}-\d{2})", str(value or "").strip())
    return m.group(1) if m else None


def _iso_datetime(value: Any) -> str | None:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return str(value).strip() if value not in (None, "") else None


@dataclass(frozen=True)
class SearchFilters:
    """Structured filters for `Index.find`. Hard filters; the voice layer decides when to relax them."""

    type: str | None = None
    people: tuple[str, ...] = ()
    places: tuple[str, ...] = ()
    since: str | None = None  # YYYY-MM-DD, inclusive, on `occurred`
    until: str | None = None

    @property
    def empty(self) -> bool:
        return not (self.type or self.people or self.places or self.since or self.until)


@dataclass(frozen=True)
class NoteRow:
    id: str
    path: str
    title: str
    type: str
    created: str | None
    occurred: str | None
    summary: str
    raw: str
    sections: str = ""  # its other "## " sections, as written
    task: TaskState | None = None  # None: not a task
    due: str | None = None  # YYYY-MM-DD, like `done`: the day it was done, if its note gives one
    done: str | None = None

    @property
    def text(self) -> str:
        """Everything written on it, once (a new card's summary and transcript are often the same words)."""
        return "\n\n".join(dict.fromkeys(t for t in map(str.strip, (self.summary, self.raw, self.sections)) if t))

    @property
    def is_page(self) -> bool:
        """A person's, place's or project's page, rather than a card."""
        return self.type in ENTITY_TYPES

    @property
    def day(self) -> str | None:
        """When it happened, else when it was written down (YYYY-MM-DD)."""
        return self.occurred or (self.created or "")[:10] or None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Related:
    """A note at the other end of a link (None: a name with no page), and what it's called."""

    title: str
    note: NoteRow | None = None


@dataclass(frozen=True)
class Connected:
    """A note and how connected it is: what it links to or lists, and the other notes that link to it or list it."""

    note: NoteRow
    links_out: int
    mentioned_in: int
    related: tuple[Related, ...]  # the notes at the other end of those links, those it links to first


@dataclass(frozen=True)
class SearchResult:
    note: NoteRow
    score: float
    snippet: str

    def as_dict(self) -> dict[str, Any]:
        return {**self.note.as_dict(), "score": self.score, "snippet": self.snippet}


@dataclass(frozen=True)
class KnownEntity:
    """A person, place or project: one with its own page, or a name already used on a card."""

    name: str
    kind: str
    keys: frozenset[str]  # normalised title, aliases and filename
    has_page: bool


@dataclass(frozen=True)
class FileState:
    id: str
    mtime: float
    hash: str


@dataclass
class _Keys:
    """Everything a note can be referred to by: title, filename, aliases, id."""

    values: set[str] = field(default_factory=set)

    def add(self, *items: str) -> None:
        self.values.update(k for k in map(norm_key, items) if k)


def _texts_to_embed(title: str, summary: str | None, raw: str | None, sections: str | None) -> list[str]:
    """What a card is found by: its summary and transcript, then each of its sections, all under its title."""
    said = "\n".join(filter(None, (summary, raw)))
    pieces = [*passages(said, EMBED_CHARS), *passages(sections or "", EMBED_CHARS)]
    return ["\n".join(filter(None, (title, piece))) for piece in pieces or [""]]


class Index:
    def __init__(self, db_path: Path, path_exists: Callable[[str], bool] = lambda _rel: True):
        """`path_exists(relpath)` tells the index whether a vault file still exists (used to tell a
        rename from a duplicated id)."""
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._path_exists = path_exists
        self._lock = threading.RLock()
        self.db = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self._migrate()

    def _migrate(self) -> None:
        with self._lock, self.db:
            try:
                row = self.db.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
            except sqlite3.OperationalError:
                row = None
            if row and row[0] != SCHEMA_VERSION:
                log.warning("index schema changed (%s -> %s); rebuilding", row[0], SCHEMA_VERSION)
                for table in TABLES:
                    self.db.execute(f"DROP TABLE IF EXISTS {table}")  # constant names only
            self.db.executescript(SCHEMA)
            self.db.execute("INSERT OR REPLACE INTO meta VALUES('schema_version', ?)", (SCHEMA_VERSION,))

    def close(self) -> None:
        with self._lock:
            self.db.close()

    # ------------------------------------------------------------ writes
    def file_states(self) -> dict[str, FileState]:
        with self._lock:
            rows = self.db.execute("SELECT id, path, mtime, hash FROM notes").fetchall()
        return {r["path"]: FileState(r["id"], r["mtime"], r["hash"]) for r in rows}

    def hash_for_path(self, relpath: str) -> str | None:
        with self._lock:
            r = self.db.execute("SELECT hash FROM notes WHERE path=?", (relpath,)).fetchone()
        return r["hash"] if r else None

    def id_for_path(self, relpath: str) -> str | None:
        with self._lock:
            r = self.db.execute("SELECT id FROM notes WHERE path=?", (relpath,)).fetchone()
        return r["id"] if r else None

    def touch_mtime(self, relpath: str, mtime: float) -> None:
        with self._lock, self.db:
            self.db.execute("UPDATE notes SET mtime=? WHERE path=?", (mtime, relpath))

    def _choose_id(self, relpath: str, card: Card) -> str:
        """The card's own id, unless another existing file already uses it (copied in an editor).
        Notes without an id get a path-based one; the system never edits a file just to add one."""
        if card.id:
            clash = self.db.execute("SELECT path FROM notes WHERE id=? AND path<>?", (card.id, relpath)).fetchone()
            if not clash or not self._path_exists(clash["path"]):
                return card.id
            log.warning("duplicate id %s in %s and %s; using a path id for the latter", card.id, clash["path"], relpath)
        return f"p:{relpath}"

    def upsert(self, relpath: str, card: Card, mtime: float, hash_: str) -> str:
        """Index one note. Returns its id."""
        parts = Path(relpath).parts
        note_type = card.type
        if note_type == "note" and parts and parts[0] in ENTITY_FOLDERS:
            note_type = ENTITY_FOLDERS[parts[0]].value
        stem = Path(relpath).stem
        title = card.title or stem

        with self._lock, self.db:
            note_id = self._choose_id(relpath, card)
            old = self.db.execute("SELECT id FROM notes WHERE path=?", (relpath,)).fetchone()
            if old and old["id"] != note_id:
                self._delete_id(old["id"])
            self._delete_id(note_id)  # a rename keeps the id but changes the path

            created = _iso_datetime(card.meta.get("created"))
            said = _iso_date(card.meta.get("occurred")) or _iso_date(card.meta.get("date"))
            due = _iso_date(card.meta.get(DUE))
            occurred = said or due or _iso_date(created)
            self.db.execute(
                "INSERT INTO notes(id, path, title, type, created, occurred, summary, raw, sections,"
                " mtime, hash, dated, task, due, done, me, quiet) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    note_id,
                    relpath,
                    title,
                    note_type,
                    created,
                    occurred,
                    card.summary,
                    card.raw,
                    "\n\n".join(filter(None, (card.extra, card.link_notes))),
                    mtime,
                    hash_,
                    bool(said),
                    card.task,
                    due,
                    _iso_date(card.meta.get(DONE)),
                    card.meta.get("me") is True and note_type == EntityKind.PERSON.value,
                    card.quiet,
                ),
            )
            keys = _Keys()
            keys.add(title, stem, note_id, *card.aliases)
            self.db.executemany("INSERT INTO note_keys VALUES(?,?)", [(note_id, k) for k in keys.values])
            refs = card.entity_refs()
            self.db.executemany(
                "INSERT INTO note_entities VALUES(?,?,?,?)",
                [(note_id, r.kind.value, r.name, norm_key(r.name)) for r in refs],
            )
            self.db.executemany(
                "INSERT INTO links VALUES(?,?,?,?,?)",
                [(note_id, ln.target, norm_key(ln.target), ln.reason, ln.kind.value) for ln in card.links],
            )
            extra = " ".join([*card.tags, *(r.name for r in refs), *card.aliases])
            self.db.execute(
                "INSERT INTO notes_fts(note_id, title, summary, raw, extra, sections) VALUES(?,?,?,?,?,?)",
                (note_id, title, card.summary, card.raw, extra, "\n".join((card.extra, card.link_notes))),
            )
        return note_id

    def _delete_id(self, note_id: str) -> None:
        self.db.execute("DELETE FROM note_keys WHERE note_id=?", (note_id,))
        self.db.execute("DELETE FROM note_entities WHERE note_id=?", (note_id,))
        self.db.execute("DELETE FROM links WHERE src_id=?", (note_id,))
        self.db.execute("DELETE FROM notes_fts WHERE note_id=?", (note_id,))
        self.db.execute("DELETE FROM note_vec WHERE note_id=?", (note_id,))  # changed text needs a new vector
        self.db.execute("DELETE FROM notes WHERE id=?", (note_id,))

    def delete_path(self, relpath: str) -> bool:
        with self._lock, self.db:
            r = self.db.execute("SELECT id FROM notes WHERE path=?", (relpath,)).fetchone()
            if not r:
                return False
            self._delete_id(r["id"])
            return True

    # ------------------------------------------------------------ vectors
    def use_embedding_model(self, name: str) -> None:
        """Vectors from different models can't be compared: a new model means every card is embedded again."""
        with self._lock, self.db:
            row = self.db.execute("SELECT value FROM meta WHERE key='embed_model'").fetchone()
            if row and row[0] == name:
                return
            if row:
                log.warning("embedding model changed (%s -> %s); every card will be embedded again", row[0], name)
            self.db.execute("DELETE FROM note_vec")
            self.db.execute("INSERT OR REPLACE INTO meta VALUES('embed_model', ?)", (name,))

    def unembedded(self, limit: int) -> list[tuple[str, list[str]]]:
        """Cards without vectors yet: (id, the texts to embed: what it says first, then each section)."""
        with self._lock:
            rows = self.db.execute(_UNEMBEDDED_SQL, (limit,)).fetchall()
        return [(r["id"], _texts_to_embed(r["title"], r["summary"], r["raw"], r["sections"])) for r in rows]

    def unembedded_count(self) -> int:
        with self._lock:
            sql = "SELECT count(*) FROM (" + _UNEMBEDDED_SQL.removesuffix(" LIMIT ?") + ")"  # noqa: S608 - constants
            return int(self.db.execute(sql).fetchone()[0])

    def store_vectors(self, vectors: Iterable[tuple[str, int, bytes]]) -> None:
        """(id, which of its texts, vector) for each text of `unembedded`."""
        with self._lock, self.db:
            self.db.executemany("INSERT OR REPLACE INTO note_vec VALUES(?,?,?)", list(vectors))

    def vectors(self, filters: SearchFilters | None = None) -> list[tuple[str, bytes]]:
        """(id, vector) for every embedded passage of the cards that pass `filters`."""
        with self._lock:
            rows = self.db.execute(_VECTOR_SQL, self._filter_params(filters or SearchFilters())).fetchall()
        return [(r["note_id"], r["vec"]) for r in rows]

    # ------------------------------------------------------------ reads
    @staticmethod
    def _row(r: sqlite3.Row) -> NoteRow:
        return NoteRow(
            r["id"], r["path"], r["title"], r["type"], r["created"], r["occurred"], r["summary"] or "", r["raw"] or "",
            r["sections"] or "", TaskState(r["task"]) if r["task"] else None, r["due"], r["done"],
        )  # fmt: skip

    def recent(self, limit: int = 50, type: str | None = None) -> list[NoteRow]:
        """The newest notes first (by when they happened, else when they were written), optionally of one type."""
        with self._lock:
            rows = self.db.execute(_RECENT_SQL, (type, type, limit)).fetchall()
        return [self._row(r) for r in rows]

    def get(self, note_id: str) -> NoteRow | None:
        with self._lock:
            r = self.db.execute("SELECT * FROM notes WHERE id=?", (note_id,)).fetchone()
        return self._row(r) if r else None

    def at(self, relpath: str) -> NoteRow | None:
        """The note in this file."""
        note_id = self.id_for_path(relpath)
        return self.get(note_id) if note_id else None

    def me(self) -> list[NoteRow]:
        """The person pages marked as you (one, unless edited by hand), most recently changed first."""
        with self._lock:
            rows = self.db.execute("SELECT * FROM notes WHERE me ORDER BY mtime DESC").fetchall()
        return [self._row(r) for r in rows]

    def kept_quiet(self) -> set[str]:
        """Ids of the notes not to bring up unasked: those marked so, and every note that lists or links to a page
        marked so. Your own page speaks for itself only, or nearly everything would go quiet with it."""
        with self._lock:
            marked = self.db.execute("SELECT id FROM notes WHERE quiet").fetchall()
            about = self.db.execute(
                "WITH named AS (SELECT k.key FROM note_keys k JOIN notes n ON n.id = k.note_id"
                "               WHERE n.quiet AND NOT n.me AND n.type IN (SELECT value FROM json_each(?)))"
                " SELECT note_id FROM note_entities WHERE key IN named"
                " UNION SELECT src_id FROM links WHERE target_key IN named",
                (json.dumps(ENTITY_TYPES),),
            ).fetchall()
        return {r[0] for r in (*marked, *about)}

    def resolve(self, name: str) -> list[NoteRow]:
        """Notes whose title, filename, alias or id matches `name` (case-insensitive)."""
        with self._lock:
            rows = self.db.execute(
                "SELECT DISTINCT n.* FROM notes n JOIN note_keys k ON k.note_id = n.id WHERE k.key = ?",
                (norm_key(name),),
            ).fetchall()
        return [self._row(r) for r in rows]

    def count(self) -> dict[str, int]:
        with self._lock:
            rows = self.db.execute("SELECT type, COUNT(*) AS c FROM notes GROUP BY type").fetchall()
        return {r["type"]: r["c"] for r in rows}

    def names_by_use(self, today: date) -> list[str]:
        """People, places and projects (pages, and names used on cards), the likeliest to come up first: each note
        mentioning one counts, a recent note for more than an old one. A page nothing mentions comes last."""
        uses = {name: notes for kind in ENTITY_TYPES for name, notes in self.mentions(kind).items()}
        with self._lock:
            written = dict(self.db.execute("SELECT id, substr(created, 1, 10) FROM notes").fetchall())

        def weight(note_id: str) -> float:
            try:
                age = max((today - date.fromisoformat(written.get(note_id) or "")).days, 0)
            except ValueError:  # undated: as good as never
                return 0.0
            return 1 / (1 + age / RECENT_DAYS)

        return sorted(uses, key=lambda name: -sum(map(weight, uses[name])))

    def entities(self) -> list[KnownEntity]:
        with self._lock:
            pages = self.db.execute(
                "SELECT n.id, n.title, n.type, k.key FROM notes n JOIN note_keys k ON k.note_id = n.id"
                " WHERE n.type IN (SELECT value FROM json_each(?))",
                (json.dumps(ENTITY_TYPES),),
            ).fetchall()
            used = self.db.execute("SELECT DISTINCT name, kind FROM note_entities").fetchall()
        found: dict[str, KnownEntity] = {}
        for note_id, title, kind, key in pages:
            if key == norm_key(note_id):
                continue
            prev = found.get(norm_key(title))
            keys = (prev.keys if prev else frozenset()) | {key, norm_key(title)}
            found[norm_key(title)] = KnownEntity(title, kind, keys, has_page=True)
        page_keys = {k for e in found.values() for k in e.keys}
        for name, kind in used:
            if norm_key(name) not in page_keys:
                found.setdefault(norm_key(name), KnownEntity(name, kind, frozenset({norm_key(name)}), has_page=False))
        return list(found.values())

    def mentions(self, kind: str) -> dict[str, set[str]]:
        """Each person, place or project of this kind (by its page's title, else the name used) and the ids of the
        notes that list it or link to it. Aliases count as the same one; a page nothing mentions has no ids."""
        with self._lock:
            pages = self.db.execute(
                "SELECT n.id, n.title, k.key FROM notes n JOIN note_keys k ON k.note_id = n.id WHERE n.type = ?",
                (kind,),
            ).fetchall()
            used = self.db.execute("SELECT note_id, name, key FROM note_entities WHERE kind = ?", (kind,)).fetchall()
            linked = self.db.execute("SELECT src_id, target_key FROM links").fetchall()
        name_for = {key: title for _, title, key in pages}
        found: dict[str, set[str]] = {title: set() for _, title, _ in pages}
        page_ids = {note_id for note_id, _, _ in pages}
        for note_id, used_name, key in used:
            name = name_for.setdefault(key, used_name)  # an unpaged name: the first spelling seen
            found.setdefault(name, set()).add(note_id)
        for src_id, key in linked:
            if key in name_for and src_id not in page_ids:
                found[name_for[key]].add(src_id)
        return found

    def undated(self, type: str) -> list[NoteRow]:
        """Notes of this type that don't say when they happened; the newest written first."""
        with self._lock:
            rows = self.db.execute(
                "SELECT * FROM notes WHERE type = ? AND NOT dated ORDER BY created DESC, title", (type,)
            ).fetchall()
        return [self._row(r) for r in rows]

    def connected(self) -> list[Connected]:
        """Every note, with its links each way (a card listing a person or place counts as a link to its page)."""
        with self._lock:
            rows = self.db.execute("SELECT * FROM notes").fetchall()
            keys = self.db.execute("SELECT note_id, key FROM note_keys").fetchall()
            out = self.db.execute(
                "SELECT src_id, target, target_key FROM links UNION ALL SELECT note_id, name, key FROM note_entities"
            ).fetchall()
        notes = {r["id"]: self._row(r) for r in rows}
        owner: dict[str, set[str]] = {}
        for note_id, key in keys:
            owner.setdefault(key, set()).add(note_id)
        links_out: dict[str, int] = {}
        names: dict[str, dict[str, None]] = {}  # what each note links to, in order
        incoming: dict[str, dict[str, None]] = {}  # the notes linking to each note
        for src, target, key in out:
            links_out[src] = links_out.get(src, 0) + 1
            names.setdefault(src, {})[target] = None
            for dst in owner.get(key, set()) - {src}:
                incoming.setdefault(dst, {})[src] = None
        connected = []
        for note_id, note in notes.items():
            sources = [notes[i] for i in incoming.get(note_id, {}) if i in notes]
            found: dict[str, Related] = {}
            for name in names.get(note_id, {}):
                ends: list[NoteRow | None] = [
                    notes[i] for i in owner.get(norm_key(name), ()) if i in notes and i != note_id
                ]
                for end in ends or [None]:
                    found.setdefault(end.id if end else name, Related(end.title if end else name, end))
            for source in sources:
                found.setdefault(source.id, Related(source.title, source))
            connected.append(Connected(note, links_out.get(note_id, 0), len(sources), tuple(found.values())))
        return connected

    def backlinks(self, note_id: str) -> list[dict[str, Any]]:
        """Notes that link to this one, plus cards that list it (as a person/place/project) in frontmatter."""
        with self._lock:
            linked = self.db.execute(
                "SELECT DISTINCT l.src_id, l.reason, l.kind, n.title FROM links l"
                " JOIN note_keys k ON k.key = l.target_key JOIN notes n ON n.id = l.src_id"
                " WHERE k.note_id = ? AND l.src_id <> ?",
                (note_id, note_id),
            ).fetchall()
            listed = self.db.execute(
                "SELECT DISTINCT e.note_id, n.title FROM note_entities e"
                " JOIN note_keys k ON k.key = e.key JOIN notes n ON n.id = e.note_id"
                " WHERE k.note_id = ? AND e.note_id <> ?",
                (note_id, note_id),
            ).fetchall()
        out = [{"id": r["src_id"], "title": r["title"], "reason": r["reason"], "kind": r["kind"]} for r in linked]
        have = {o["id"] for o in out}
        out += [
            {"id": r["note_id"], "title": r["title"], "reason": None, "kind": "entity"}
            for r in listed
            if r["note_id"] not in have
        ]
        return out

    def _expand_names(self, names: Iterable[str]) -> str | None:
        """JSON list of a name plus, if it names an entity page, that page's title and every alias."""
        keys: set[str] = set()
        for name in names:
            k = norm_key(name)
            keys.add(k)
            rows = self.db.execute(
                "SELECT key FROM note_keys WHERE note_id IN (SELECT note_id FROM note_keys WHERE key = ?)"
                " AND key NOT LIKE 'p:%'",
                (k,),
            ).fetchall()
            keys.update(r[0] for r in rows)
        return json.dumps(sorted(keys)) if keys else None

    def _filter_params(self, f: SearchFilters) -> list[Any]:
        people, places = self._expand_names(f.people), self._expand_names(f.places)
        # a person's or place's own page counts as one of their notes
        return [f.type, f.type, people, people, people, places, places, places, *(f.since, f.until) * 3]

    @staticmethod
    def terms(query: str) -> list[str]:
        """The words of `query` that keyword search uses."""
        tokens = (t.replace('"', "") for t in TOKEN_RE.findall(query.lower()))
        return list(dict.fromkeys(t for t in tokens if t not in STOPWORDS and len(t) > 1))

    @classmethod
    def _match_expr(cls, query: str) -> str | None:
        return " OR ".join(f'"{t}"' for t in cls.terms(query)) or None

    def notes_with(self, term: str) -> set[str]:
        """Ids of the notes that contain `term` (or a form of it: "watched" finds "watch")."""
        with self._lock:
            rows = self.db.execute("SELECT note_id FROM notes_fts WHERE notes_fts MATCH ?", (f'"{term}"',)).fetchall()
        return {r[0] for r in rows}

    def find(self, query: str = "", filters: SearchFilters | None = None, limit: int = 10) -> list[SearchResult]:
        """Keyword search (BM25) narrowed by structured filters. With no keywords, filters alone list notes."""
        f = filters or SearchFilters()
        match = self._match_expr(query)
        with self._lock:
            params = self._filter_params(f)
            if match:
                rows = self.db.execute(_KEYWORD_SQL, [match, *params, limit]).fetchall()
                return [SearchResult(self._row(r), -r["score"], r["snip"] or "") for r in rows]
            if f.empty:
                return []
            rows = self.db.execute(_FILTER_ONLY_SQL, [*params, limit]).fetchall()
        return [SearchResult(self._row(r), 0.0, (r["summary"] or r["raw"] or "")[:120]) for r in rows]
