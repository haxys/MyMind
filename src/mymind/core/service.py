"""The memory service: keeps the vault (source of truth), the index and the history consistent.

Everything that changes the vault goes through here, so a write is always indexed and versioned together.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from ulid import ULID

from .card import Card, CardDraft, EntityKind, Link, LinkKind
from .embedding import Embedder, Vectors
from .history import UNDO_PREFIX, Commit, DebouncedCommitter, History, rename_message
from .index import Index, NoteRow, SearchFilters, SearchResult
from .markdown import content_hash, parse_card, render_card
from .naming import norm_key
from .renaming import Renamer
from .undo import Change, Refusal, Undo, UndoError, signed
from .vault import Vault
from .watcher import VaultWatcher

log = logging.getLogger(__name__)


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
        self.renamer = Renamer(self.vault, self.index)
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
            if unchanged or not self._index_file(path, rel, mtime):
                stats["unchanged"] += 1
                continue
            stats["indexed"] += 1
            self._edited_outside(rel)
        for rel in known.keys() - seen:
            self.index.delete_path(rel)
            stats["removed"] += 1
            self._edited_outside(rel)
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

    def _edited_outside(self, rel: str) -> None:
        """Give an edit made outside MyMind a history entry, once things are quiet."""
        if self.committer:
            self.committer.touch(rel)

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
            self._edited_outside(rel)
        return changed

    def on_file_deleted(self, path: Path) -> bool:
        try:
            rel = self.vault.rel(path)
        except ValueError:
            return False
        removed = self.index.delete_path(rel)
        if removed:
            log.info("removed from index: %s", rel)
            self._edited_outside(rel)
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
            if self.committer and self.committer.waiting(rel):
                self.committer.flush()  # an outside edit to it gets its own entry first
            path = self.vault.write(rel, text)
            self._index_file(path, rel, path.stat().st_mtime)
            self.embed_soon()
            if self.history and message:
                self.history.commit(message, [rel])
            note_id = self.index.id_for_path(rel)
        if note_id is None:  # pragma: no cover - indexing a file we just wrote cannot fail silently
            raise RuntimeError(f"{rel} was written but not indexed")
        return note_id

    def save(self, rel: str, text: str, message: str, device: str) -> str:
        """Write a note as you edited it, as one history entry. If its file isn't named for its title (a page's should
        be, and so should a card's that was), it's renamed, and every link to it follows. Returns its path. Raises
        TitleTakenError if you gave it a title whose file another page has."""
        with self.alone():
            before = self.index.at(rel) if self.vault.abs(rel).exists() else None
            title = parse_card(text, fallback_title=Path(rel).stem).title
            to = self.renamer.path_for(before, title) if before else rel
            changes = self.renamer.relinked(before, title, to, {rel: text}) if before else {}
            if to == rel and not changes.keys() - {rel}:
                self.write_note(rel, changes.get(rel, text), signed(message, device))
                return rel
            written: dict[str, str | None] = {**changes, to: changes.get(rel, text)}
            if to != rel:
                written[rel] = None
                message = rename_message(rel, to)
            self.rewrite(written, signed(message, device))
            return to

    def _follow_title(self, before: NoteRow, rel: str) -> None:
        """Links follow a title changed in an editor. The file keeps its name: the editor has it open."""
        after = self.index.at(rel)
        if after is None or after.title == before.title:
            return
        for other, text in self.renamer.relinked(before, after.title, rel).items():
            self._put_back(other, text)
            self._edited_outside(other)

    def remember(self, draft: CardDraft, created: datetime | None = None) -> tuple[str, str]:
        """Create a new card from a draft. Returns (id, vault-relative path)."""
        when = (created or datetime.now().astimezone()).replace(microsecond=0)
        card = draft.to_card(str(ULID()), when.isoformat()).stamped()
        rel = self.vault.new_card_path(draft.title, when)
        return self.write_note(rel, render_card(card), signed(f"remember: {draft.title}", draft.device)), rel

    def edit_card(self, rel: str, change: Callable[[Card], Card], message: str) -> str:
        """Read a note, apply `change`, write it back as one history entry. Returns the note's id."""
        with self.alone():
            card = parse_card(self.vault.read(rel), fallback_title=Path(rel).stem)
            return self.write_note(rel, render_card(change(card)), message)

    def add_entity(self, kind: EntityKind, name: str, device: str | None = None) -> str:
        """Create a page for a person, place or project, unless there already is one. Returns its path."""
        rel = self.vault.entity_path(kind, name)
        if not self.vault.abs(rel).exists():
            message = signed(f"add {kind.value}: {name}", device)
            self.write_note(rel, render_card(self.blank_page(kind, name)), message)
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
                self.history.commit(message, changes)

    def set_me(self, name: str, device: str | None = None) -> str:
        """Mark `name`'s person page (made if need be) as you, and no other. Returns its path."""
        rel = self.add_entity(EntityKind.PERSON, name, device)
        for other in self.index.me():
            if other.path != rel:
                self.edit_card(other.path, lambda c: replace(c, meta={k: v for k, v in c.meta.items() if k != "me"}),
                               signed(f"not me: {other.title}", device))  # fmt: skip
        self.edit_card(rel, lambda c: replace(c, meta={**c.meta, "me": True}), signed(f"me: {name}", device))
        return rel

    def about_me(self, title: str, device: str | None = None) -> str:
        """Your About Me page: the person page marked as you, made with `title` if there's none. Returns its path."""
        me = self.index.me()
        return me[0].path if me else self.set_me(title, device)

    def bring_up(self, rel: str, wanted: bool, device: str | None = None) -> None:
        """Let replays and interviews bring a note up, or not. A question finds it either way."""
        with self.alone():
            card = parse_card(self.vault.read(rel), fallback_title=Path(rel).stem)
            if card.quiet == wanted:
                message = f"{'bring up again' if wanted else 'keep quiet'}: {card.title}"
                self.edit_card(rel, lambda c: c.kept_quiet(not wanted), signed(message, device))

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
                self.history.commit(message, [rel])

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

    def undo(self, device: str) -> Change:
        """Take back `device`'s latest change that isn't undone yet. Returns what it was; raises UndoError if none, or
        if one of its notes was changed since (that change would be lost)."""
        if not self.history:
            raise UndoError(Refusal.OFF)
        with self.alone():
            latest = self._latest_change(device)
            if latest is None:
                raise UndoError(Refusal.NOTHING)
            commit, change = latest
            self._put_all_back(Undo(self.history).before(commit, self._current))
            self.history.commit(f"{UNDO_PREFIX}{commit.sha[:8]}: {commit.message}", commit.paths)
        return change

    def last_change(self, device: str) -> Change | None:
        """What `undo` would take back for `device`, and when it was made; None if nothing."""
        latest = self._latest_change(device)
        return latest[1] if latest else None

    def _latest_change(self, device: str) -> tuple[Commit, Change] | None:
        if not self.history:
            return None
        if self.committer:
            self.committer.flush()  # outside edits get their own entry first
        return Undo(self.history).latest(device)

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
