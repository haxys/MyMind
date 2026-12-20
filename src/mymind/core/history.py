"""Automatic version history of the vault (git, via dulwich — no git install needed)."""

from __future__ import annotations

import logging
import threading
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dulwich import porcelain
from dulwich.object_store import tree_lookup_path
from dulwich.objects import Blob
from dulwich.objects import Commit as GitCommit
from dulwich.repo import Repo

log = logging.getLogger(__name__)

GITIGNORE = """\
# Managed by MyMind
audio/
.obsidian/workspace*.json
.obsidian/cache
.trash/
.DS_Store
Thumbs.db
"""

AUTHOR = b"MyMind <mymind@localhost>"


@dataclass
class Commit:
    sha: str
    message: str
    time: float
    paths: list[str]


class History:
    def __init__(self, vault: Path):
        self.vault = Path(vault)
        self._lock = threading.Lock()

    def ensure(self) -> None:
        """Create the repository (and .gitignore) if the vault has none yet."""
        if (self.vault / ".git").exists():
            return
        self.vault.mkdir(parents=True, exist_ok=True)
        porcelain.init(str(self.vault))
        gi = self.vault / ".gitignore"
        if not gi.exists():
            gi.write_text(GITIGNORE, encoding="utf-8", newline="\n")
        self.commit("init: start version history")

    def commit(self, message: str) -> str | None:
        """Stage every change in the vault and commit it. Returns the sha, or None if nothing changed."""
        with self._lock, closing(Repo(str(self.vault))) as repo:
            self._stage_all(repo)
            if not self._has_staged_changes(repo) and self._has_head(repo):
                return None
            sha: bytes = porcelain.commit(
                repo,
                message=message.encode("utf-8"),
                author=AUTHOR,
                committer=AUTHOR,
                sign=False,  # automatic commits never sign, whatever the user's global git config says
                no_verify=True,
            )
            log.info("history: %s (%s)", message, sha[:8].decode())
            return sha.decode()

    def _stage_all(self, repo: Repo) -> None:
        porcelain.add(repo)  # new and modified files, respecting .gitignore
        deleted = [p for p in porcelain.status(repo).unstaged if not (self.vault / p.decode()).exists()]
        if deleted:
            porcelain.remove(repo, [str(self.vault / p.decode()) for p in deleted], cached=True)

    @staticmethod
    def _has_staged_changes(repo: Repo) -> bool:
        staged = porcelain.status(repo).staged
        return bool(staged["add"] or staged["delete"] or staged["modify"])

    @staticmethod
    def _has_head(repo: Repo) -> bool:
        try:
            repo.head()
        except KeyError:
            return False
        return True

    def log(self, limit: int = 20, path: str | None = None) -> list[Commit]:
        """Most recent commits first; with `path`, only commits that touched that file."""
        with self._lock, closing(Repo(str(self.vault))) as repo:
            try:
                walker = repo.get_walker(paths=[path.encode()] if path else None, max_entries=limit)
            except KeyError:  # no commits yet
                return []
            return [self._to_commit(entry) for entry in walker]

    def read(self, sha: str, path: str) -> str | None:
        """The file as it was in commit `sha`, or None if that commit or file doesn't exist."""
        with self._lock, closing(Repo(str(self.vault))) as repo:
            try:
                commit = repo[sha.encode()]
                if not isinstance(commit, GitCommit):
                    return None
                _, blob_id = tree_lookup_path(repo.__getitem__, commit.tree, path.encode())
                blob = repo[blob_id]
            except (KeyError, ValueError, NotADirectoryError):
                return None
        return blob.data.decode("utf-8") if isinstance(blob, Blob) else None

    def before(self, sha: str, path: str) -> str | None:
        """The file as it was just before commit `sha`, or None if it didn't exist then."""
        with self._lock, closing(Repo(str(self.vault))) as repo:
            commit = repo[sha.encode()]
            parents = commit.parents if isinstance(commit, GitCommit) else []
        return self.read(parents[0].decode(), path) if parents else None

    @staticmethod
    def _to_commit(entry: Any) -> Commit:
        paths: set[str] = set()
        for change in entry.changes():
            first = change[0] if isinstance(change, list) else change  # merges report lists
            side = first.new if first.new is not None and first.new.path else first.old
            if side is not None and side.path:
                paths.add(side.path.decode())
        c = entry.commit
        return Commit(c.id.decode(), c.message.decode("utf-8", "replace").strip(), c.commit_time, sorted(paths))


class DebouncedCommitter:
    """Batches outside edits into one commit after a quiet period."""

    def __init__(self, history: History, quiet_s: float = 30.0):
        self.history = history
        self.quiet_s = quiet_s
        self._paths: set[str] = set()
        self._timer: threading.Timer | None = None
        self._lock = threading.Lock()

    def touch(self, relpath: str) -> None:
        with self._lock:
            self._paths.add(relpath)
            if self._timer:
                self._timer.cancel()
            self._timer = threading.Timer(self.quiet_s, self.flush)
            self._timer.daemon = True
            self._timer.start()

    def flush(self) -> str | None:
        with self._lock:
            paths = sorted(self._paths)
            self._paths.clear()
            if self._timer:
                self._timer.cancel()
                self._timer = None
        if not paths:
            return None
        shown = ", ".join(paths[:3]) + (f" (+{len(paths) - 3} more)" if len(paths) > 3 else "")
        try:
            return self.history.commit(f"external edit: {shown}")
        except Exception:  # never let history break indexing
            log.exception("history commit failed")
            return None
