"""Menu-bar (macOS) / system-tray (Windows, Linux) icon. The client's main interface."""

from __future__ import annotations

import contextlib
import logging
import webbrowser
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from .app import ClientApp, State

if TYPE_CHECKING:
    from PIL import Image

log = logging.getLogger(__name__)

COLORS = {
    State.IDLE: None,  # outline only
    State.LISTENING: (220, 38, 38),  # red
    State.THINKING: (245, 158, 11),  # amber
    State.SPEAKING: (37, 99, 235),  # blue
    State.CONFIRM: (37, 99, 235),
    State.OFFLINE: (120, 120, 120),
    State.ERROR: (120, 120, 120),
    State.PAUSED: (120, 120, 120),
}
MARKS = {State.CONFIRM: "?", State.ERROR: "!", State.OFFLINE: "/", State.PAUSED: "‖"}
LABELS = {
    State.IDLE: "Ready",
    State.LISTENING: "Listening…",
    State.THINKING: "Thinking…",
    State.SPEAKING: "Speaking",
    State.CONFIRM: "Waiting for your answer",
    State.OFFLINE: "Server unreachable: captures are saved and sent when it's back",
    State.ERROR: "Problem (see log)",
    State.PAUSED: "Push-to-talk paused",
}


def icon_image(state: State, size: int = 64) -> Image.Image:
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    pad = size // 8
    box = (pad, pad, size - pad, size - pad)
    color = COLORS.get(state)
    if color is None:
        d.ellipse(box, outline=(40, 40, 40, 255), width=max(2, size // 12))
    else:
        d.ellipse(box, fill=(*color, 255))
    mark = MARKS.get(state)
    if mark:
        c = size // 2
        if mark == "/":
            d.line((pad * 2, size - pad * 2, size - pad * 2, pad * 2), fill=(255, 255, 255, 255), width=size // 10)
        elif mark == "‖":
            w = size // 10
            d.rectangle((c - 2 * w, c - 3 * w, c - w, c + 3 * w), fill=(255, 255, 255, 255))
            d.rectangle((c + w, c - 3 * w, c + 2 * w, c + 3 * w), fill=(255, 255, 255, 255))
        else:
            d.text((c, c), mark, fill=(255, 255, 255, 255), anchor="mm", font_size=size // 2)
    return img


class Tray:
    def __init__(
        self,
        app: ClientApp,
        on_quit: Callable[[], None],
        on_mode_change: Callable[[str], None],
        open_settings: Callable[[], None] | None = None,  # where the OS lets the shortcut work (macOS)
    ):
        import pystray

        self.app = app
        self.on_quit = on_quit
        self.on_mode_change = on_mode_change
        self._images = {s: icon_image(s) for s in State}
        item = pystray.MenuItem
        self.icon = pystray.Icon(
            "mymind",
            self._images[State.IDLE],
            "MyMind",
            menu=pystray.Menu(
                item(lambda _: f"MyMind: {LABELS[self.app.state]}", None, enabled=False),
                item(lambda _: f"Last: {self._short(self.app.last_reply) or '—'}", None, enabled=False),
                item(
                    lambda _: f"⚠ {self._short(self.app.mic_problem)} (see log)",
                    None,
                    enabled=False,
                    visible=lambda _: bool(self.app.mic_problem),
                ),
                item(
                    "⚠ The shortcut needs your permission: open Settings…",
                    open_settings or (lambda: None),
                    visible=lambda _: bool(self.app.shortcut_problem),
                ),
                item(
                    lambda _: f"⚠ {self._short(self.app.backup_warning)}",
                    lambda: webbrowser.open(self.app.cfg.server),
                    visible=lambda _: bool(self.app.backup_warning),
                ),
                item(
                    lambda _: f"⚠ {self._short(self.app.server_problem)}",
                    self._pair,
                    visible=lambda _: bool(self.app.server_problem),
                ),
                item(
                    lambda _: f"Queued captures: {self.app.queued_count()}",
                    None,
                    enabled=False,
                    visible=lambda _: self.app.queued_count() > 0,
                ),
                pystray.Menu.SEPARATOR,
                item("Talk now (toggle)", self.app.toggle),
                item("Open MyMind", lambda: webbrowser.open(self.app.cfg.server)),
                item("Pair with a server…", self._pair),
                pystray.Menu.SEPARATOR,
                item(
                    "Tap to start/stop",
                    lambda: self._mode("tap"),
                    checked=lambda _: self.app.cfg.mode == "tap",
                    radio=True,
                ),
                item(
                    "Hold to talk",
                    lambda: self._mode("hold"),
                    checked=lambda _: self.app.cfg.mode == "hold",
                    radio=True,
                ),
                item(
                    "Pause push-to-talk",
                    lambda: self.app.set_paused(not self.app.paused),
                    checked=lambda _: self.app.paused,
                ),
                pystray.Menu.SEPARATOR,
                item(f"Shortcut: {self.app.cfg.shortcut}", None, enabled=False),
                item("Quit MyMind", self.quit),
            ),
        )
        app.subscribe(self._update)

    @staticmethod
    def _short(s: str, n: int = 48) -> str:
        return s if len(s) <= n else s[: n - 1] + "…"

    def _mode(self, mode: str) -> None:
        self.app.cfg.mode = mode
        self.on_mode_change(mode)

    def _update(self, app: ClientApp) -> None:
        self.icon.icon = self._images[app.state]
        self.icon.title = f"MyMind: {LABELS[app.state]}"
        with contextlib.suppress(Exception):
            self.icon.update_menu()

    def _pair(self) -> None:
        from .pairing_page import PairingPage

        PairingPage(self.app.cfg, lambda p: self.app.use_server(p.server, p.token, p.cert_pem)).show()

    def quit(self) -> None:
        self.on_quit()
        self.icon.stop()

    def run(self, setup: Callable[[], None]) -> None:
        """Blocks. On macOS this must be the main thread."""

        def _setup(icon: Any) -> None:
            icon.visible = True
            setup()

        self.icon.run(setup=_setup)
