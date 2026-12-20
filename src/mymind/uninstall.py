"""`mymind uninstall`: stop MyMind and take it off this computer. Your notes are never deleted."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from . import powershell
from .autostart import label
from .ollama import OUR_OLLAMA
from .powershell import literal
from .setup import yes
from .update import installed_by_uv

if TYPE_CHECKING:
    from .autostart import Autostart
    from .client.here import PushToTalk
    from .setup import Console

OLLAMA_AT_BOOT = Path(f"/Library/LaunchDaemons/{label(OUR_OLLAMA)}.plist")  # what setup may have made, on macOS


@dataclass
class Parts:
    """What uninstalling works with; each can be replaced, to run it without the real system."""

    console: Console
    server_starts: Callable[[bool], Autostart]  # at boot, or at login
    push_to_talk: PushToTalk
    remove_program: Callable[[], str]  # takes this copy of MyMind away; says how it went
    forget_pairing: Callable[[], None] = lambda: None  # the client's token, kept in the system's keychain
    stop_running: Callable[[], None] = lambda: None  # Windows: what a start at login set going isn't stopped with it
    ollama_at_boot: Path = OLLAMA_AT_BOOT


class Uninstall:
    def __init__(self, parts: Parts):
        self.parts = parts
        self.say = parts.console.say
        self.ask = parts.console.ask

    def run(self, state: Path, client_dir: Path, *, confirmed: bool = False) -> int:
        if not confirmed and not yes(self.ask("Stop MyMind and remove it from this computer? (y/n)", "n")):
            self.say("Nothing was changed.")
            return 1
        self._stop_starting(state)
        vault = self._vault(state)
        self._settings(state, client_dir, vault)
        if vault is not None:
            self.say(f"\nYour notes are still in {vault}: delete that folder yourself if you don't want them.")
        if self.parts.ollama_at_boot.exists():
            self.say(
                f"Ollama still starts when this computer starts ({self.parts.ollama_at_boot}), as other programs "
                "may use it. To stop that: sudo launchctl bootout system/{label(OUR_OLLAMA)}, then delete the file."
            )
        self.say(f"\n{self.parts.remove_program()}")
        return 0

    def _stop_starting(self, state: Path) -> None:
        if (state / "config.toml").exists():
            from .local import server_job

            job = server_job(state)
            for at_boot in (False, True):  # (on Linux both are one systemd unit)
                starts = self.parts.server_starts(at_boot)
                if starts.status(job).installed:
                    starts.uninstall(job)
                    self.say("The server is stopped, and no longer starts by itself.")
        for done in self.parts.push_to_talk.remove():
            self.say(done)
        self.parts.stop_running()

    def _vault(self, state: Path) -> Path | None:
        from .config import Config, ConfigError

        if not (state / "config.toml").exists():
            return None
        try:
            return Config.load(state).vault
        except (ConfigError, OSError):
            return None

    def _settings(self, state: Path, client_dir: Path, vault: Path | None) -> None:
        folders = [d for d in (state, client_dir) if d.exists()]
        if not folders:
            return
        keeping = vault is not None and any(vault.resolve().is_relative_to(d.resolve()) for d in folders)
        where = " and ".join(str(d) for d in folders)
        if keeping:  # notes kept inside the settings folder: deleting it would delete them
            self.say(f"\nMyMind's settings stay in {where}, as your notes are in there too.")
            return
        question = f"\nAlso delete MyMind's settings, search index and paired devices ({where})? Your notes stay. (y/n)"
        if not yes(self.ask(question, "n")):
            self.say(f"Kept: {where}. Setting MyMind up again later finds them.")
            return
        self.parts.forget_pairing()
        for d in folders:
            shutil.rmtree(d, ignore_errors=True)
        self.say(f"Deleted {where}.")


# ------------------------------------------------------------------ this computer
def forget_pairing() -> None:  # pragma: no cover - the system's keychain
    from contextlib import suppress

    from .client.config import KEYRING_SERVICE, ClientConfig

    server = ClientConfig.load().server
    with suppress(Exception):  # keyring backends raise anything; and there may be no token to forget
        import keyring

        keyring.delete_password(KEYRING_SERVICE, server)


def remove_program(uv: str | None, *, windows: bool) -> str:  # pragma: no cover - takes this copy away
    if not installed_by_uv():
        folder = Path(sys.prefix).parent
        return f"This copy of MyMind runs from its source folder: delete the folder to remove it ({folder})."
    if uv is None:
        return "Last step: uv, which installed MyMind, isn't there; delete MyMind's folder: " + sys.prefix
    if not windows:
        code = subprocess.run([uv, "tool", "uninstall", "mymind"], check=False).returncode  # noqa: S603 - uv
        return "MyMind is uninstalled." if code == 0 else f"uv couldn't remove MyMind (error {code})."
    # A running program can't be deleted on Windows, and this is one: uv does it once this has finished.
    found = subprocess.run([uv, "tool", "dir", "--bin"], capture_output=True, text=True, check=False)  # noqa: S603 - uv
    bin_dir = found.stdout.strip()
    script = (
        f"Start-Sleep 3; & {literal(uv)} tool uninstall mymind; "
        f"Remove-Item -ErrorAction SilentlyContinue {literal(bin_dir + '\\mymind*.exe.old')}"
    )
    flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]  # Windows only
    subprocess.Popen(powershell.command(script), creationflags=flags, env=os.environ.copy())  # noqa: S603 - PowerShell
    return "MyMind's programs are removed in a few seconds, once this command has finished."
