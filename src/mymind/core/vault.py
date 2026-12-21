"""The vault: a folder of plain markdown files. The source of truth."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

from .card import ENTITY_FOLDERS, EntityKind
from .naming import safe_filename, slugify

FOLDERS = ("cards", "people", "places", "projects", "topics", "inbox")
IGNORED_DIRS = {"audio", "inbox"}  # not indexed as notes
ENTITY_FOLDER_FOR = {kind: folder for folder, kind in ENTITY_FOLDERS.items()}  # person -> "people"


class Vault:
    def __init__(self, root: Path):
        self.root = Path(root).expanduser().resolve()

    def ensure(self) -> None:
        for d in FOLDERS:
            (self.root / d).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ paths
    def rel(self, path: Path | str) -> str:
        p = Path(path)
        if not p.is_absolute():
            return p.as_posix()
        return p.resolve().relative_to(self.root).as_posix()

    def abs(self, relpath: str) -> Path:
        """The file's absolute path. Raises ValueError for a path that leads outside the vault."""
        path = (self.root / relpath).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"{relpath} is outside the vault")
        return path

    def is_note_path(self, path: Path | str) -> bool:
        """True for markdown files that should be indexed."""
        p = Path(path)
        if p.suffix.lower() != ".md":
            return False
        try:
            parts = Path(self.rel(p)).parts
        except ValueError:
            return False
        if any(part.startswith(".") for part in parts):
            return False  # .git, .obsidian, .trash, dotfiles
        return not (parts and parts[0] in IGNORED_DIRS)

    def iter_notes(self) -> Iterator[Path]:
        for dirpath, dirnames, filenames in os.walk(self.root):
            rel_dir = Path(dirpath).relative_to(self.root)
            dirnames[:] = [
                d for d in dirnames if not d.startswith(".") and not (rel_dir == Path(".") and d in IGNORED_DIRS)
            ]
            for f in filenames:
                p = Path(dirpath) / f
                if self.is_note_path(p):
                    yield p

    # ------------------------------------------------------------ I/O
    def read(self, relpath: str) -> str:
        return self.abs(relpath).read_text(encoding="utf-8")

    def write(self, relpath: str, text: str) -> Path:
        """Atomic write with LF line endings."""
        path = self.abs(relpath)
        path.parent.mkdir(parents=True, exist_ok=True)
        text = text.replace("\r\n", "\n")
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".mymind-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
            os.replace(tmp, path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        return path

    def _unique(self, base: str, ext: str) -> str:
        """`base.ext`, or `base-2.ext`, `base-3.ext`… if taken (or reserved with a `.part` file)."""
        rel, n = f"{base}.{ext}", 2
        while self.abs(rel).exists() or self.abs(rel).with_suffix(".part").exists():
            rel, n = f"{base}-{n}.{ext}", n + 1
        return rel

    def new_card_path(self, title: str, when: datetime) -> str:
        return self._unique(f"cards/{when:%Y-%m-%d-%H%M}-{slugify(title)}", "md")

    def entity_path(self, kind: EntityKind, name: str) -> str:
        return f"{ENTITY_FOLDER_FOR[kind]}/{safe_filename(name)}.md"

    def audio_path(self, when: datetime, device: str) -> str:
        """Only used by the hidden `audio.keep` debugging opt-in."""
        return self._unique(f"audio/{when:%Y-%m-%d-%H%M%S}-{slugify(device, 30)}", "opus")
