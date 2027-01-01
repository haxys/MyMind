"""`mymind update`: install MyMind again from where it came from, then restart what runs on this computer.

Only a copy installed by uv (`uv tool install`, as the setup scripts do) can update itself; one run from its source
folder is updated with git and `uv sync`."""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
import time
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from . import powershell
from .powershell import literal

if TYPE_CHECKING:
    from .autostart import Autostart, Run
    from .client.here import PushToTalk

RECEIPT = "uv-receipt.toml"  # what uv writes in each tool it installs: how it was installed
PYTHON = "3.13"
NOTHING_NEW = "Nothing to upgrade"  # uv, of the packages MyMind uses, even when it has just reinstalled MyMind
FROM_SOURCE = (
    "This copy of MyMind runs from its source folder, so it updates with the folder: `git pull` there, then "
    "`uv sync` with your extras."
)


@dataclass
class Installed:
    """This copy of MyMind, as uv installed it."""

    extras: list[str]  # e.g. ["server", "client", "stt-mlx"]
    launchers: list[Path]  # the `mymind` and `mymind-client` programs uv made

    @classmethod
    def at(cls, prefix: Path) -> Installed | None:
        """The copy whose environment is `prefix` (this one: `sys.prefix`), or None if uv didn't install it."""
        try:
            tool = tomllib.loads((prefix / RECEIPT).read_text(encoding="utf-8"))["tool"]
        except (OSError, KeyError, tomllib.TOMLDecodeError):
            return None
        ours = next((r for r in tool.get("requirements", []) if r.get("name") == "mymind"), None)
        if ours is None:
            return None
        made = [Path(e["install-path"]) for e in tool.get("entrypoints", []) if "install-path" in e]
        scripts = prefix / "Scripts"  # Windows: the environment's own copies
        return cls(list(ours.get("extras", [])), [*made, *(scripts / p.name for p in made)])


def installed_by_uv(prefix: Path | None = None) -> bool:
    """This copy (or the one at `prefix`) was installed with uv, as the setup scripts do; not run from source."""
    return Installed.at(prefix or Path(sys.prefix)) is not None


def source_url(source: str) -> str:
    """What uv installs `mymind[...] @` from: a folder, or a git repository (with `@branch` or `@tag` if you like)."""
    if source.startswith("git+"):
        return source
    if "://" in source or source.startswith("git@"):
        return f"git+{source}"
    return Path(source).expanduser().resolve().as_uri()


@dataclass
class Update:
    """Install MyMind again with uv, then restart the server and push-to-talk here so they run it.

    On Windows a running program's files can't be replaced, so what runs is stopped first, and the `mymind`
    programs (this one included) are set aside: Windows lets a running program be renamed, not overwritten."""

    uv: str
    installed: Installed
    run: Run
    restart: Callable[[], int]
    windows: bool = False
    stop: Callable[[], None] = lambda: None
    hand_off: Callable[[list[str]], None] = lambda _command: None  # Windows: run uv once this has exited
    say: Callable[[str], None] = print

    def __call__(self, source: str | None = None) -> int:
        if source is None:
            command = [self.uv, "tool", "upgrade", "mymind", "--reinstall-package", "mymind"]
        else:
            spec = f"mymind[{','.join(self.installed.extras)}] @ {source_url(source)}"
            command = [self.uv, "tool", "install", "--force", "--reinstall-package", "mymind", "--python", PYTHON, spec]
        self.say(f"Updating MyMind from {source or 'where it was installed from'}…")
        set_aside: list[Path] = []
        if self.windows:
            self.stop()
            if source is not None:  # uv replaces the whole environment, this Python with it: not while it runs
                self.hand_off(command)
                self.say("MyMind can't replace itself while this runs: it finishes in a new window.")
                return 0
            set_aside = self._set_aside()
        code = self.run(command)
        _put_back(set_aside)  # a failed update leaves the old copy; an upgrade doesn't write the ones on the PATH
        if code != 0:
            self.say(
                f"The update didn't work (uv: error {code}). If MyMind no longer runs, run the setup script again."
            )
            if self.windows:
                self.restart()  # what was stopped runs again
            return code
        self.say("MyMind is reinstalled. Restarting what runs here…")
        return self.restart()

    def _set_aside(self) -> list[Path]:
        moved = []
        for path in self.installed.launchers:
            with contextlib.suppress(OSError):
                _aside(path).unlink(missing_ok=True)  # from the last update (unless it's still running)
                path.replace(_aside(path))
                moved.append(path)
        return moved


def _aside(path: Path) -> Path:
    return path.with_name(path.name + ".old")


def _put_back(set_aside: list[Path]) -> None:
    """Each program set aside that uv didn't write again goes back. It only starts the environment's Python, so the
    one set aside runs the new MyMind as well as a new one would."""
    for path in set_aside:
        if not path.exists():
            with contextlib.suppress(OSError):
                _aside(path).replace(path)


# ------------------------------------------------------------------ restarting
def restart_here(
    state: Path,
    server_starts: Callable[[bool], Autostart],
    push_to_talk: PushToTalk,
    *,
    say: Callable[[str], None] = print,
) -> int:
    """Restart the server and push-to-talk, where they're set to start on this computer, so they run the MyMind
    installed now. Each is started the way it's set up (at login, or at boot); one that isn't set up is left alone."""
    from .autostart import AutostartError

    try:
        if (state / "config.toml").exists():
            from .local import server_job

            job = server_job(state)
            # At login first: on Linux both are the same systemd unit, and installing it at boot would change
            # who may run it (lingering).
            starts = next((s for s in (server_starts(False), server_starts(True)) if s.status(job).installed), None)
            if starts is not None:
                starts.install(job)
                say("The server restarted.")
        if push_to_talk.restart():
            say("Push-to-talk restarted.")
    except AutostartError as e:
        say(f"It didn't restart: {e}. Run `mymind setup` to set it up again.")
        return 1
    return 0


# ------------------------------------------------------------------ this computer
def find_uv() -> str | None:  # pragma: no cover - this computer
    found = shutil.which("uv")
    if found:
        return found
    home = Path.home()
    for d in (Path(os.environ.get("XDG_BIN_HOME", home / ".local" / "bin")), home / ".cargo" / "bin"):
        for name in ("uv", "uv.exe"):
            if (d / name).exists():
                return str(d / name)
    return None


def stream(argv: Sequence[str]) -> int:
    """Run uv, showing what it says as it says it, but for `NOTHING_NEW`. (Its `--quiet` would hide errors too.)"""
    with subprocess.Popen(  # noqa: S603 - our own command
        list(argv), stderr=subprocess.PIPE, encoding="utf-8", errors="replace"
    ) as uv:
        assert uv.stderr is not None  # noqa: S101 - it's a pipe: for mypy
        for line in uv.stderr:
            if line.strip() != NOTHING_NEW:
                print(line, end="", file=sys.stderr, flush=True)
    return uv.returncode


def restart_with_new_copy(state: Path) -> int:  # pragma: no cover - runs the newly installed MyMind
    """Restart with the code just installed, not the code this process loaded."""
    argv = [sys.executable, "-m", "mymind.cli", "--state", str(state), "restart"]
    return subprocess.run(argv, check=False).returncode  # noqa: S603 - our own command


def finish_in_new_window(command: list[str], state: Path) -> None:  # pragma: no cover - Windows only
    """Run uv, then restart MyMind, in a new PowerShell window once this process (and the launcher that started it)
    have exited, so nothing of MyMind's is running while uv replaces it."""
    python = Path(sys.prefix) / "Scripts" / "python.exe"  # the same path once uv has made the environment again
    script = (
        # this process, and the `mymind.exe` that started it (not a terminal, if run as `python -m`)
        f"$ids = @({os.getpid()}) + @(Get-Process -Id {os.getppid()} -ErrorAction SilentlyContinue | "
        "Where-Object ProcessName -like 'mymind*' | ForEach-Object Id); "
        "Wait-Process -Id $ids -ErrorAction SilentlyContinue; "
        f"& {' '.join(literal(a) for a in command)}; "
        "if ($LASTEXITCODE -eq 0) { "
        f"& {literal(str(python))} -m mymind.cli --state {literal(str(state))} restart "
        "} else { Write-Host 'The update did not work: run the setup script again to put MyMind back.' }; "
        "Read-Host 'Press Enter to close this window'"
    )
    flags = subprocess.CREATE_NEW_CONSOLE  # type: ignore[attr-defined]  # Windows only
    subprocess.Popen(powershell.command(script, interactive=True), creationflags=flags)  # noqa: S603 - PowerShell


def stop_on_windows() -> None:  # pragma: no cover - Windows only
    """Quit push-to-talk, and stop the server and anything else running from this copy (but this process)."""
    from contextlib import suppress

    from .client.config import ClientConfig
    from .client.control import send_control

    with suppress(OSError, ValueError):
        send_control(ClientConfig.load(), "quit")
    prefix = str(Path(sys.prefix)).rstrip("\\") + "\\"
    script = (
        f"Get-Process | Where-Object {{ $_.Path -and $_.Path.StartsWith({literal(prefix)}) "
        f"-and $_.Id -notin @({os.getpid()}, {os.getppid()}) }} | Stop-Process -Force"
    )
    subprocess.run(powershell.command(script), check=False)  # noqa: S603 - PowerShell
    time.sleep(1)  # for Windows to let go of their files
