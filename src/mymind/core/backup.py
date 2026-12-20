"""Backups of the vault, and whether it has had one lately.

Git history protects against mistakes, not against losing the drive. MyMind backs up by mirroring the vault's
history into a folder you choose on another drive or a NAS (`git clone` restores it), daily, whenever the folder is
there. On macOS a Time Machine backup that includes the vault counts too. Either way, MyMind knows when the vault
last left this drive, and says so when it has been too long.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Protocol

from dulwich.refs import Ref
from dulwich.repo import Repo

log = logging.getLogger(__name__)

MIRROR = "vault.git"
EVERY = timedelta(days=1)  # how often MyMind backs up, when the folder is there
CHECK_EVERY_S = 3600.0  # how often it looks (a drive plugged in is noticed within the hour)
RESTORE = """\
MyMind backup

vault.git    the vault, with its whole history. Restore it with:
                 git clone vault.git MyMindVault
             (or open it with any git tool). The latest version of every note is in the checkout.
config.toml  the server's settings. Paired devices aren't kept: pair them again.
"""


class BackupError(Exception):
    """Why a backup couldn't be made, in words to act on."""


@dataclass(frozen=True)
class BackupStatus:
    last: datetime | None  # the latest backup known, by MyMind or by the system
    by: str  # "MyMind", "Time Machine" or ""
    due: bool  # too long ago (or never): say so
    advice: str  # what to do about it, when due
    folder: str  # MyMind's backup folder, if set
    error: str  # why MyMind's last attempt failed, if it did


class SystemBackup(Protocol):
    """A backup the system makes itself, such as Time Machine."""

    name: str

    def latest(self, path: Path) -> datetime | None:
        """When `path` was last backed up, if it's included in the system's backups."""


Run = Callable[[Sequence[str]], tuple[int, str]]


class TimeMachine:
    name = "Time Machine"

    def __init__(self, run: Run):
        self.run = run

    def latest(self, path: Path) -> datetime | None:
        code, out = self.run(["tmutil", "isexcluded", str(path)])
        if code != 0 or "[Excluded]" in out:
            return None
        code, out = self.run(["tmutil", "latestbackup"])
        stamps = re.findall(r"(\d{4}-\d{2}-\d{2}-\d{6})", out) if code == 0 else []
        return datetime.strptime(stamps[-1], "%Y-%m-%d-%H%M%S").astimezone() if stamps else None


def _run(argv: Sequence[str]) -> tuple[int, str]:  # pragma: no cover - the system's own tool
    try:
        r = subprocess.run(list(argv), capture_output=True, text=True, check=False, timeout=30)  # noqa: S603 - ours
    except (OSError, subprocess.TimeoutExpired):
        return 1, ""
    return r.returncode, r.stdout


def system_backup() -> SystemBackup | None:
    return TimeMachine(_run) if sys.platform == "darwin" else None


class Backup:
    def __init__(  # noqa: PLR0913 - keyword-only injection points (the system's backup, the clock)
        self,
        vault: Path,
        state_dir: Path,
        folder: str = "",
        *,
        warn_after_days: float = 7.0,
        system: SystemBackup | None = None,
        now: Callable[[], datetime] = lambda: datetime.now().astimezone(),
    ):
        self.vault = Path(vault)
        self.state_dir = Path(state_dir)
        self.folder = folder
        self.warn_after = timedelta(days=warn_after_days)
        self.system = system
        self.now = now
        self._lock = threading.Lock()

    @property
    def _record(self) -> Path:
        return self.state_dir / "backup.json"

    def _read(self) -> dict[str, str]:
        try:
            data = json.loads(self._record.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _write(self, **values: str) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._record.write_text(json.dumps({**self._read(), **values}), encoding="utf-8")

    def run(self) -> datetime:
        """Back up now, into the folder. Raises BackupError (recorded for `status`) if it can't."""
        with self._lock:
            try:
                when = self._mirror()
            except BackupError as e:
                self._write(error=str(e))
                raise
            self._write(last=when.isoformat(), folder=self.folder, error="")
            return when

    def _mirror(self) -> datetime:
        if not self.folder:
            raise BackupError("No backup folder is set.")
        dest = Path(self.folder).expanduser()
        if not dest.is_dir():  # never created here: an unplugged drive's folder would land on this disk
            raise BackupError(f"{dest} isn't there. Is the drive connected? (Create the folder once if it's new.)")
        if not (self.vault / ".git").exists():
            raise BackupError("The vault has no version history to back up (turn on [history]).")
        try:
            with closing(Repo(str(self.vault))) as src:
                mirror = dest / MIRROR
                target = Repo(str(mirror)) if mirror.exists() else Repo.init_bare(str(mirror), mkdir=True)
                with closing(target):
                    heads = src.refs.as_dict(Ref(b"refs/heads"))
                    src.fetch(target)  # every object the mirror lacks
                    for name, sha in heads.items():
                        target.refs[Ref(b"refs/heads/" + name)] = sha
                    head = src.refs.read_ref(Ref(b"HEAD"))
                    if head and head.startswith(b"ref: "):
                        target.refs.set_symbolic_ref(Ref(b"HEAD"), Ref(head[5:]))
            config = self.state_dir / "config.toml"
            if config.exists():
                shutil.copyfile(config, dest / "config.toml")
            (dest / "README.txt").write_text(RESTORE, encoding="utf-8")
        except OSError as e:
            raise BackupError(f"Couldn't write to {dest}: {e}") from e
        return self.now()

    def status(self) -> BackupStatus:
        record = self._read()
        ours = datetime.fromisoformat(record["last"]) if record.get("last") else None
        theirs = self.system.latest(self.vault) if self.system else None
        last, by = max(
            [(t, name) for t, name in ((ours, "MyMind"), (theirs, getattr(self.system, "name", ""))) if t],
            default=(None, ""),
        )
        due = last is None or self.now() - last > self.warn_after
        return BackupStatus(last, by, due, self._advice(last) if due else "", self.folder, record.get("error", ""))

    def _advice(self, last: datetime | None) -> str:
        if last is None and not self.folder:
            alt = f" or include the vault in {self.system.name}" if self.system else ""
            return f"Your notes aren't backed up. Choose a backup folder on another drive in Settings{alt}."
        if last is None:
            return f"Your notes haven't been backed up yet: {self._read().get('error') or 'waiting for the folder'}"
        days = (self.now() - last).days
        return f"Your notes were last backed up {days} days ago. Is the backup drive connected?"

    def due_to_run(self) -> bool:
        """Time for MyMind's own daily backup."""
        last = self._read().get("last")
        return bool(self.folder) and (not last or self.now() - datetime.fromisoformat(last) >= EVERY)


def keep_backing_up(backup: Backup, stop: threading.Event, every_s: float = CHECK_EVERY_S) -> None:
    """Back up daily while the server runs, whenever the folder is there. Run it in a thread; set `stop` to end."""
    while not stop.is_set():
        if backup.due_to_run():
            try:
                log.info("backed up the vault to %s at %s", backup.folder, backup.run())
            except BackupError as e:
                log.warning("backup skipped: %s", e)
        stop.wait(every_s)
