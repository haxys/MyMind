"""Local control socket so other tools can trigger push-to-talk: `mymind-client toggle`."""

from __future__ import annotations

import contextlib
import secrets
import socket
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING

from .config import ClientConfig

if TYPE_CHECKING:
    from .app import ClientApp

COMMANDS = {  # what other tools can ask the running client: `mymind-client <command>`
    "toggle": "start or stop listening in the running client",
    "start": "start listening",
    "stop": "stop listening",
    "quit": "quit the running client",
    "shortcut": "say whether the push-to-talk shortcut works, and if not, how to fix it",
}
SHORTCUT_WORKS = "The shortcut works."


class ControlServer:
    """Local control socket so other tools can trigger push-to-talk: `mymind-client toggle`.

    Needed on Linux/Wayland (bind a desktop shortcut to it); also handy for macOS Shortcuts or a Stream Deck.
    Listens on 127.0.0.1 only and requires a random secret stored in a file only this user can read.
    """

    def __init__(self, app: ClientApp, quit: Callable[[], None] | None = None):
        self.app = app
        self.path = app.cfg.dir / "control"
        self.secret = secrets.token_hex(16)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(4)
        self._actions: dict[str, Callable[[], None]] = {
            "toggle": app.toggle,
            "start": app.start_listening,
            "stop": app.stop_listening,
        }
        if quit is not None:
            self._actions["quit"] = quit

    def start(self) -> None:
        port = self.sock.getsockname()[1]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(f"{port} {self.secret}\n", encoding="utf-8")
        with contextlib.suppress(OSError):  # e.g. filesystems without POSIX permissions
            self.path.chmod(0o600)
        threading.Thread(target=self._serve, name="mymind-control", daemon=True).start()

    def _serve(self) -> None:
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            with conn:
                conn.settimeout(2)
                try:
                    line = conn.recv(256).decode().strip()
                except (OSError, UnicodeDecodeError):
                    continue
                secret, _, cmd = line.partition(" ")
                if not secrets.compare_digest(secret, self.secret):
                    continue
                action = self._actions.get(cmd)
                if action:
                    threading.Thread(target=action, daemon=True).start()
                reply = (self.app.shortcut_problem or SHORTCUT_WORKS) if cmd == "shortcut" else self.app.state.value
                conn.sendall(f"{reply}\n".encode())

    def stop(self) -> None:
        self.sock.close()
        self.path.unlink(missing_ok=True)


def send_control(cfg: ClientConfig, cmd: str) -> str:
    port, secret = (cfg.dir / "control").read_text(encoding="utf-8").split()
    with socket.create_connection(("127.0.0.1", int(port)), timeout=2) as s:
        s.sendall(f"{secret} {cmd}\n".encode())
        reply = b""
        while chunk := s.recv(1024):  # the client closes the connection after its one line
            reply += chunk
        return reply.decode().strip()


def tray_running(cfg: ClientConfig) -> bool:
    """A tray is running for this user: its control socket answers. (A tray that crashed leaves a file that doesn't.)"""
    try:
        send_control(cfg, "state")  # not a command: it only answers with its state
    except (OSError, ValueError):
        return False
    return True


class RunningTray:
    """The tray running for this user, if any, reached through its control socket."""

    def __init__(self, cfg: ClientConfig):
        self.cfg = cfg

    def running(self) -> bool:
        return tray_running(self.cfg)

    def quit(self) -> None:
        with contextlib.suppress(OSError, ValueError):
            send_control(self.cfg, "quit")

    def shortcut_problem(self) -> str:
        """What stops its shortcut working, or "" (also when it isn't running)."""
        try:
            reply = send_control(self.cfg, "shortcut")
        except (OSError, ValueError):
            return ""
        return "" if reply == SHORTCUT_WORKS else reply
