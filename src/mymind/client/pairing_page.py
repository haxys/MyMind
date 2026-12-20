"""The pairing page in your browser: this computer, a server on the network, or an address you type.

The page is served by the client itself, on 127.0.0.1 only, at a URL with a one-time secret: no other program or
website can drive it without the secret, and a cross-site request can't send it (requests are JSON, and the Host
must be the page's own). There's nothing to install: every system has a browser, not every Python has a GUI toolkit.
"""

from __future__ import annotations

import json
import logging
import secrets
import threading
import time
import webbrowser
from collections.abc import Callable
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlparse

from .config import ClientConfig
from .pairing import Paired, Pairing, PairingError

if TYPE_CHECKING:
    from ..discovery import Found
    from ..local import ThisComputer

log = logging.getLogger(__name__)

WAIT_S = 15 * 60  # how long the page stays open
CLOSE_AFTER_S = 10.0  # the page stays up this long after pairing, so it can show that it worked


def _look() -> list[Found]:
    from ..discovery import look

    try:
        return look()
    except OSError as e:  # no network, or multicast blocked
        raise PairingError(f"Couldn't look on the network ({e}). Enter the server's address instead.") from e


class PairingPage:
    """The pairing page in your browser: this computer, a server on the network, or an address you type.
    `done` is set when this device is paired (here or by the client meanwhile) or you cancel."""

    def __init__(
        self,
        cfg: ClientConfig,
        on_paired: Callable[[Paired], None] | None = None,
        *,
        here: ThisComputer | None = None,
        look: Callable[[], list[Found]] | None = None,
    ):
        self.pairing = Pairing(cfg)
        self.look = look or _look
        self.cfg = cfg
        self.on_paired = on_paired
        if here is None:
            from ..local import ThisComputer

            here = ThisComputer(cfg)
        self.here = here
        self.secret = secrets.token_urlsafe(24)
        self.paired: Paired | None = None
        self.problem = ""  # why setting up this computer didn't work
        self.done = threading.Event()
        self._server_before = cfg.server  # pairing again: another server than this one counts
        self._http = ThreadingHTTPServer(("127.0.0.1", 0), _handler(self))
        self._thread = threading.Thread(target=self._http.serve_forever, name="pairing-page", daemon=True)

    @property
    def address(self) -> str:
        return f"127.0.0.1:{self._http.server_address[1]}"

    @property
    def url(self) -> str:
        return f"http://{self.address}/?k={self.secret}"

    def start(self) -> PairingPage:
        self._thread.start()
        return self

    def close(self) -> None:
        self._http.shutdown()
        self._http.server_close()

    def show(self, wait_s: float = WAIT_S) -> PairingPage:
        """Open the page in the browser without waiting; it closes itself once paired, cancelled or `wait_s` on."""
        self.start()
        print(f"Pair this device in your browser: {self.url}")
        webbrowser.open(self.url)

        def close_later() -> None:
            if self.done.wait(wait_s):
                time.sleep(CLOSE_AFTER_S)
            self.close()

        threading.Thread(target=close_later, name="pairing-page-close", daemon=True).start()
        return self

    def _finish(self, paired: Paired) -> dict[str, Any]:
        self.paired = paired
        if self.on_paired:
            self.on_paired(paired)
        self.done.set()
        return {"server": paired.server, "device": paired.device}

    # ------------------------------------------------------------ requests
    def answer(self, action: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        steps: dict[str, Callable[[], dict[str, Any]]] = {
            "here": self._this_computer,
            "state": self._state,
            "discover": lambda: {"servers": [asdict(f) for f in self.look()]},
            "reach": lambda: {"fingerprint": self.pairing.reach(str(body.get("server", "")))},
            "pair": lambda: self._finish(self.pairing.finish(str(body.get("code", "")), str(body.get("device", "")))),
            "cancel": self._cancel,
        }
        step = steps.get(action)
        if step is None:
            return 404, {"error": "no such step"}
        try:
            return 200, step()
        except PairingError as e:
            return 400, {"error": str(e)}

    def _cancel(self) -> dict[str, Any]:
        self.done.set()
        return {}

    def _this_computer(self) -> dict[str, Any]:
        if paired := self.here.pair():
            return self._finish(paired)
        self.problem = ""
        self.here.start_server()

        def pair_when_up() -> None:
            if paired := self.here.pair(wait_s=self.here.wait_s):
                self._finish(paired)
            elif not self.done.is_set():
                self.problem = f"The server on this computer didn't start. Its log is {self.here.log}"

        threading.Thread(target=pair_when_up, name="pair-this-computer", daemon=True).start()
        return {"waiting": "Setting up MyMind on this computer. The first start can take a minute."}

    def _state(self) -> dict[str, Any]:
        if self.paired:
            return {"server": self.paired.server, "device": self.paired.device}
        if self.cfg.server and self.cfg.server != self._server_before:  # the client paired meanwhile
            self.done.set()
            return {"server": self.cfg.server, "device": self.cfg.device}
        return {"problem": self.problem} if self.problem else {}

    def form(self) -> dict[str, str]:
        return {"server": self.cfg.server, "device": self.cfg.device}


def _handler(page: PairingPage) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            log.debug("pairing page: " + format, *args)

        def _ours(self, secret: str | None) -> bool:
            return self.headers.get("Host") == page.address and secrets.compare_digest(secret or "", page.secret)

        def _send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")  # the URL holds the secret
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                             "style-src 'unsafe-inline'; connect-src 'self'")  # fmt: skip
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            u = urlparse(self.path)
            if u.path != "/" or not self._ours(parse_qs(u.query).get("k", [""])[0]):
                self._send(404, b"Not found", "text/plain")
                return
            html = PAGE.replace("{{form}}", json.dumps(page.form()).replace("<", "\\u003c"))
            self._send(200, html.encode(), "text/html; charset=utf-8")

        def do_POST(self) -> None:
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            except ValueError:
                body = None
            if (
                not isinstance(body, dict)
                or self.headers.get_content_type() != "application/json"
                or not self._ours(str(body.get("k", "")))
            ):
                self._send(403, b'{"error": "not allowed"}', "application/json")
                return
            status, answer = page.answer(self.path.strip("/"), body)
            self._send(status, json.dumps(answer).encode(), "application/json")

    return Handler


PAGE = (Path(__file__).parent / "pairing.html").read_text(encoding="utf-8")
