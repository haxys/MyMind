"""The memory service: keeps the vault (source of truth), the index and the history consistent.

Everything that changes the vault goes through here, so a write is always indexed and versioned together.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from ulid import ULID

from .card import ENTITY_FOLDERS, Card, CardDraft, EntityKind, Link, LinkKind
from .embedding import Embedder, Vectors
from .history import UNDO_PREFIX, Commit, DebouncedCommitter, History, rename_message
from .index import Index, NoteRow, SearchFilters, SearchResult
from .markdown import content_hash, parse_card, render_card
from .naming import norm_key, safe_filename
from .renaming import TitleTakenError, linkable, relink
from .vault import Vault
from .watcher import VaultWatcher

log = logging.getLogger(__name__)


UNDO_LOOKBACK = 200  # commits searched for this device's latest change


@dataclass(frozen=True)
class Change:
    """A change `undo` would take back: what it was, and when it was made."""

    what: str
    at: datetime


class UndoError(Exception):
    """Nothing was undone; the message says why, in words to speak."""


@dataclass(frozen=True)
class NoteLink:
    target: str  # as written: "Rafael", "Lisbon 2023 trip"
    kind: str  # person | place | project | explicit | mention
    reason: str | None
    path: str | None  # the note it leads to; None if there is none yet


class MemoryService:
    def __init__(  # noqa: PLR0913 - keyword-only settings and injected strategies
        self,
        vault_dir: Path,
        state_dir: Path,
        *,
        history: bool = True,
        watch_quiet_s: float = 2.0,
        commit_quiet_s: float = 30.0,
        embedder: Embedder | None = None,
        summarize: Callable[[str], str] | None = None,
    ):
        self.vault = Vault(vault_dir)
        self.vault.ensure()
        self.state_dir = Path(state_dir).expanduser()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.index = Index(self.state_dir / "index.sqlite", path_exists=lambda rel: self.vault.abs(rel).exists())
        self.history = History(self.vault.root) if history else None
        if self.history:
            self.history.ensure()
        self.committer = DebouncedCommitter(self.history, commit_quiet_s) if self.history else None
        self.watch_quiet_s = watch_quiet_s
        self._watcher: VaultWatcher | None = None
        self._write_lock = threading.RLock()
        self.vectors = Vectors(self.index, embedder)
        self.summarize = summarize  # a card's summary from its transcript; None: summaries are never remade

    # ------------------------------------------------------------ keeping the index in line with the vault
    def scan(self) -> dict[str, int]:
        """Bring the index up to date (startup, `mymind reindex`)."""
        known = self.index.file_states()
        stats = {"indexed": 0, "unchanged": 0, "removed": 0}
        seen = set()
        for path in self.vault.iter_notes():
            rel = self.vault.rel(path)
            seen.add(rel)
            mtime = path.stat().st_mtime
            unchanged = rel in known and known[rel].mtime == mtime
            stats["unchanged" if unchanged or not self._index_file(path, rel, mtime) else "indexed"] += 1
        for rel in known.keys() - seen:
            self.index.delete_path(rel)
            stats["removed"] += 1
        return stats

    @property
    def embedder(self) -> Embedder | None:
        return self.vectors.embedder

    def embed_missing(self) -> int:
        """Embed every card that has no vector yet; see `Vectors.missing`."""
        return self.vectors.missing()

    def use_embedder(self, embedder: Embedder | None) -> None:
        """Switch embedding model (or to none). A different model embeds every card again, in the background."""
        self.vectors.use(embedder)
        self.vectors.soon()

    def embed_soon(self) -> None:
        self.vectors.soon()

    def rebuild(self) -> dict[str, int]:
        """Drop everything from the index and rebuild it from the vault."""
        for rel in self.index.file_states():
            self.index.delete_path(rel)
        return self.scan()

    def _index_file(self, path: Path, rel: str, mtime: float) -> bool:
        """Index one file if its content changed. Returns True if it was (re)indexed."""
        text = path.read_text(encoding="utf-8", errors="replace")
        digest = content_hash(text)
        if self.index.hash_for_path(rel) == digest:
            self.index.touch_mtime(rel, mtime)
            return False
        card = parse_card(text, fallback_title=path.stem)
        if self.summarize and card.summary_state() == "rewrite":  # a corrected transcript, an untouched summary
            card = replace(card, summary=self.summarize(card.raw)).stamped()
            text = render_card(card)
            path = self.vault.write(rel, text)
            digest, mtime = content_hash(text), path.stat().st_mtime
            log.info("summary made again from the corrected transcript: %s", rel)
        self.index.upsert(rel, card, mtime, digest)
        return True

    def on_file_changed(self, path: Path) -> bool:
        """Watcher callback. The system's own writes are already indexed, so their hash matches and they're skipped."""
        if not self.vault.is_note_path(path) or not path.exists():
            return False
        rel = self.vault.rel(path)
        with self.alone():
            before = self.index.at(rel)
            changed = self._index_file(path, rel, path.stat().st_mtime)
            if changed and before:
                self._follow_title(before, rel)
        if changed:
            log.info("reindexed (outside edit): %s", rel)
            self.embed_soon()
            if self.committer:
                self.committer.touch(rel)
        return changed

    def on_file_deleted(self, path: Path) -> bool:
        try:
            rel = self.vault.rel(path)
        except ValueError:
            return False
        removed = self.index.delete_path(rel)
        if removed:
            log.info("removed from index: %s", rel)
            if self.committer:
                self.committer.touch(rel)
        return removed

    def start_watching(self) -> None:
        if not self._watcher:
            self._watcher = VaultWatcher(
                self.vault.root, self.vault.is_note_path, self.on_file_changed, self.on_file_deleted, self.watch_quiet_s
            )
            self._watcher.start()

    def stop_watching(self) -> None:
        if self._watcher:
            self._watcher.stop()
            self._watcher = None
        if self.committer:
            self.committer.flush()

    def close(self) -> None:
        self.stop_watching()
        self.index.close()

    # ------------------------------------------------------------ system writes
    def alone(self) -> AbstractContextManager[object]:
        """While this is held, nothing else changes the vault: for reading a note, then changing it by what it says."""
        return self._write_lock

    def write_note(self, rel: str, text: str, message: str | None) -> str:
        """Write a file, index it immediately, and commit it as one history entry. Returns the note's id."""
        with self._write_lock:
            path = self.vault.write(rel, text)
            self._index_file(path, rel, path.stat().st_mtime)
            self.embed_soon()
            if self.history and message:
                self.history.commit(message)
            note_id = self.index.id_for_path(rel)
        if note_id is None:  # pragma: no cover - indexing a file we just wrote cannot fail silently
            raise RuntimeError(f"{rel} was written but not indexed")
        return note_id

    def save(self, rel: str, text: str, message: str, device: str) -> str:
        """Write a note as you edited it, as one history entry. If its file isn't named for its title (a page's should
        be, and so should a card's that was), it's renamed, and every link to it follows. Returns its path. Raises
        TitleTakenError if you gave it a title whose file another page has."""
        before = self.index.at(rel) if self.vault.abs(rel).exists() else None
        title = parse_card(text, fallback_title=Path(rel).stem).title
        to = self._renamed_path(before, title) if before else rel
        changes = self._relinked(before, title, to, {rel: text}) if before else {}
        if to == rel and not changes.keys() - {rel}:
            self.write_note(rel, changes.get(rel, text), f"{message} [{device}]")
            return rel
        written: dict[str, str | None] = {**changes, to: changes.get(rel, text)}
        if to != rel:
            written[rel] = None
            message = rename_message(rel, to)
        self.rewrite(written, f"{message} [{device}]")
        return to

    def _renamed_path(self, before: NoteRow, title: str) -> str:
        """Where a note belongs once it has this title: pages, and cards named for their title, are found by it."""
        path = PurePosixPath(before.path)
        titled = parse_card(self.vault.read(before.path)).title  # "" if it only goes by its file's name
        named_for_title = path.parts[0] in ENTITY_FOLDERS or path.stem == safe_filename(titled)
        to = path.with_name(f"{safe_filename(title)}.md").as_posix()
        if not named_for_title or to.casefold() == before.path.casefold():
            return before.path
        if self.vault.abs(to).exists():
            if title == before.title:  # you didn't ask for a new name: leave the file as it is
                return before.path
            raise TitleTakenError(title)
        return to

    def _relinked(self, before: NoteRow, title: str, to: str, edited: Mapping[str, str]) -> dict[str, str]:
        """The new text of each note with a link that would no longer lead to `before`, once it has this title and
        path. A link that could also have meant another note is left as it is. `edited`: texts not written yet."""
        stem = PurePosixPath(to).stem
        lost = {norm_key(before.title), norm_key(PurePosixPath(before.path).stem)} - {norm_key(title), norm_key(stem)}
        if not lost:
            return {}
        others = {name: [n for n in self.index.resolve(name) if n.id != before.id] for name in lost}

        def led_here(name: str, kind: EntityKind | None) -> bool:
            if norm_key(name) not in lost:
                return False
            all_named = [before, *others[norm_key(name)]]
            return ([n for n in all_named if n.type == kind] or all_named) == [before]

        def free(name: str) -> bool:
            return linkable(name) and all(n.id == before.id for n in self.index.resolve(name))

        target = next((name for name in (title, stem) if free(name)), before.id)
        changes = {}
        for path in self.vault.iter_notes():
            rel = self.vault.rel(path)
            text = edited.get(rel) or path.read_text(encoding="utf-8", errors="replace")
            if any(name in norm_key(text) for name in lost) and (new := relink(text, led_here, target)) != text:
                changes[rel] = new
        return changes

    def _follow_title(self, before: NoteRow, rel: str) -> None:
        """Links follow a title changed in an editor. The file keeps its name: the editor has it open."""
        after = self.index.at(rel)
        if after is None or after.title == before.title:
            return
        for other, text in self._relinked(before, after.title, rel, {}).items():
            self._put_back(other, text)
            if self.committer:
                self.committer.touch(other)

    def remember(self, draft: CardDraft, created: datetime | None = None) -> tuple[str, str]:
        """Create a new card from a draft. Returns (id, vault-relative path)."""
        when = (created or datetime.now().astimezone()).replace(microsecond=0)
        card = draft.to_card(str(ULID()), when.isoformat()).stamped()
        rel = self.vault.new_card_path(draft.title, when)
        device = f" [{draft.device}]" if draft.device else ""
        return self.write_note(rel, render_card(card), f"remember: {draft.title}{device}"), rel

    def edit_card(self, rel: str, change: Callable[[Card], Card], message: str) -> str:
        """Read a note, apply `change`, write it back as one history entry. Returns the note's id."""
        with self.alone():
            card = parse_card(self.vault.read(rel), fallback_title=Path(rel).stem)
            return self.write_note(rel, render_card(change(card)), message)

    def add_entity(self, kind: EntityKind, name: str, device: str | None = None) -> str:
        """Create a page for a person, place or project, unless there already is one. Returns its path."""
        rel = self.vault.entity_path(kind, name)
        if not self.vault.abs(rel).exists():
            where = f" [{device}]" if device else ""
            self.write_note(rel, render_card(self.blank_page(kind, name)), f"add {kind.value}: {name}{where}")
        return rel

    @staticmethod
    def blank_page(kind: EntityKind, name: str) -> Card:
        """A page for a person, place or project, not written yet."""
        return Card(meta={"id": str(ULID()), "type": kind.value}, title=name)

    def edit_page(self, kind: EntityKind, name: str, change: Callable[[Card], Card], message: str) -> str:
        """Apply `change` to a person's, place's or project's page, made first if there's none, as one history
        entry. Returns its path."""
        rel = self.vault.entity_path(kind, name)
        with self.alone():
            if self.vault.abs(rel).exists():
                self.edit_card(rel, change, message)
            else:
                self.write_note(rel, render_card(change(self.blank_page(kind, name))), message)
        return rel

    def rewrite(self, changes: Mapping[str, str | None], message: str) -> None:
        """Write (or, for None, delete) many notes as one history entry, so one undo takes it all back."""
        if self.committer:
            self.committer.flush()  # outside edits get their own entry first
        if self.history:
            self.history.commit("external edit")
        with self._write_lock:
            self._put_all_back(changes)
            if self.history:
                self.history.commit(message)

    def set_me(self, name: str, device: str | None = None) -> str:
        """Mark `name`'s person page (made if need be) as you, and no other. Returns its path."""
        where = f" [{device}]" if device else ""
        rel = self.add_entity(EntityKind.PERSON, name, device)
        for other in self.index.me():
            if other.path != rel:
                self.edit_card(other.path, lambda c: replace(c, meta={k: v for k, v in c.meta.items() if k != "me"}),
                               f"not me: {other.title}{where}")  # fmt: skip
        self.edit_card(rel, lambda c: replace(c, meta={**c.meta, "me": True}), f"me: {name}{where}")
        return rel

    def about_me(self, title: str, device: str | None = None) -> str:
        """Your About Me page: the person page marked as you, made with `title` if there's none. Returns its path."""
        me = self.index.me()
        return me[0].path if me else self.set_me(title, device)

    def is_stale(self, rel: str) -> bool:
        """The transcript was corrected after you edited the summary: the summary may be out of date."""
        return parse_card(self.vault.read(rel)).summary_state() == "stale"

    def resummarize(self, rel: str, message: str) -> str:
        """Make the summary again from the transcript, replacing yours."""
        summarize = self.summarize or (lambda raw: raw)
        return self.edit_card(rel, lambda card: replace(card, summary=summarize(card.raw)).stamped(), message)

    def delete(self, rel: str, message: str) -> None:
        """Delete a note from the vault and the index, as one history entry (so `undo` brings it back)."""
        if self.committer:
            self.committer.flush()  # outside edits to it get their own entry first, so the history has them
        with self._write_lock:
            self.vault.abs(rel).unlink()
            self.index.delete_path(rel)
            if self.history:
                self.history.commit(message)

    def add_link(self, rel: str, link: Link, message: str) -> str:
        """Add a link (with its reason) to a card's `## Links`, unless it already links there."""

        def change(card: Card) -> Card:
            if any(norm_key(ln.target) == norm_key(link.target) and ln.kind == LinkKind.EXPLICIT for ln in card.links):
                return card
            return replace(card, links=[*card.links, link])

        return self.edit_card(rel, change, message)

    def links(self, text: str) -> list[NoteLink]:
        """Where a note's links lead: the people, places and projects in its fields, then its [[links]]."""
        card = parse_card(text)
        found: dict[str, NoteLink] = {}
        named = [(ref.name, ref.kind.value, None) for ref in card.entity_refs()]
        for target, kind, reason in [*named, *((ln.target, ln.kind.value, ln.reason) for ln in card.links)]:
            if norm_key(target) not in found:
                rows = self.index.resolve(target)
                found[norm_key(target)] = NoteLink(target, kind, reason, rows[0].path if rows else None)
        return list(found.values())

    def undo(self, device: str) -> str:
        """Take back `device`'s latest change that isn't undone yet. Returns what it was; raises UndoError if none, or
        if one of its notes was changed since (that change would be lost)."""
        if not self.history:
            raise UndoError("Version history is off, so I can't undo.")
        if self.committer:
            self.committer.flush()  # outside edits get their own entry first
        target = self._latest_change(self.history, device)
        if target is None:
            raise UndoError("There's nothing of yours to undo.")
        with self._write_lock:
            for path in target.paths:
                if self._current(path) != self.history.read(target.sha, path):
                    raise UndoError("That note was changed since, so I left it. Its history is in the web UI.")
            self._put_all_back({path: self.history.before(target.sha, path) for path in target.paths})
            self.history.commit(f"{UNDO_PREFIX}{target.sha[:8]}: {target.message}")
        return target.message.removesuffix(f" [{device}]")

    def last_change(self, device: str) -> Change | None:
        """What `undo` would take back for `device`, and when it was made; None if nothing."""
        if not self.history:
            return None
        if self.committer:
            self.committer.flush()
        target = self._latest_change(self.history, device)
        if target is None:
            return None
        return Change(target.message.removesuffix(f" [{device}]"), datetime.fromtimestamp(target.time, UTC))

    @staticmethod
    def _latest_change(history: History, device: str) -> Commit | None:
        """`device`'s latest history entry that hasn't been undone (an undo entry names the one it undid)."""
        undone: set[str] = set()
        for commit in history.log(limit=UNDO_LOOKBACK):
            if commit.message.startswith(UNDO_PREFIX):
                undone.add(commit.message[len(UNDO_PREFIX) :].split(":", 1)[0])
            elif commit.message.endswith(f"[{device}]") and commit.sha[:8] not in undone:
                return commit
        return None

    def _current(self, rel: str) -> str | None:
        try:
            return self.vault.read(rel)
        except FileNotFoundError:
            return None

    def _put_all_back(self, texts: Mapping[str, str | None]) -> None:
        for rel, text in sorted(texts.items(), key=lambda t: t[1] is not None):  # a renamed note's old file goes first
            self._put_back(rel, text)

    def _put_back(self, rel: str, text: str | None) -> None:
        if text is None:
            self.vault.abs(rel).unlink(missing_ok=True)
            self.index.delete_path(rel)
        elif self.vault.is_note_path(self.vault.abs(rel)):
            path = self.vault.write(rel, text)
            self._index_file(path, rel, path.stat().st_mtime)
            self.embed_soon()
        else:
            self.vault.write(rel, text)

    def find(self, query: str = "", filters: SearchFilters | None = None, limit: int = 10) -> list[SearchResult]:
        return self.index.find(query, filters, limit)
