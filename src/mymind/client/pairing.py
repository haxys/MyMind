"""Pairing this device with a server: reach it and show its fingerprint, then pair with a one-time code.

Used from the terminal (`mymind-client pair`) and from the pairing page in your browser (`pairing_page`)."""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlparse

from ..certs import fingerprint
from ..net import DEFAULT_PORT
from .config import ClientConfig
from .connection import ServerError, fetch_server_cert, pair


class PairingError(Exception):
    """Something the person can fix, in words they can act on."""


def server_url(typed: str) -> str:
    """What someone types ("my-server.local", "192.168.1.20:9443") as the server's URL, https and port included."""
    text = typed.strip().rstrip("/")
    if not text:
        raise PairingError("Enter the server's name or address.")
    if "://" not in text:
        text = "https://" + text
    u = urlparse(text)
    if u.scheme != "https":
        raise PairingError("The server's address starts with https://, not " + u.scheme + "://.")
    if not u.hostname:
        raise PairingError(f"{typed.strip()!r} isn't a server name or address.")
    try:
        port = u.port or DEFAULT_PORT
    except ValueError as e:
        raise PairingError(f"{typed.strip()!r} has a port that isn't a number.") from e
    host = f"[{u.hostname}]" if ":" in u.hostname else u.hostname
    return f"https://{host}:{port}"


@dataclass(frozen=True)
class Paired:
    server: str
    device: str
    token: str
    cert_pem: str


class Pairing:
    """Two steps: reach the server and show its fingerprint; then, once you've compared it, pair with the code."""

    def __init__(self, cfg: ClientConfig):
        self.cfg = cfg
        self._server: str | None = None
        self._pem: str | None = None

    def reach(self, typed: str) -> str:
        """Connect to the server and return its certificate's fingerprint, to compare with the server's own."""
        url = server_url(typed)
        try:
            pem = fetch_server_cert(url)
        except OSError as e:
            raise PairingError(f"Can't reach {url}: is the server running, and is the name right? ({e})") from e
        self._server, self._pem = url, pem
        return fingerprint(pem)

    def finish(self, code: str, device: str | None = None) -> Paired:
        """Pair with the one-time code and save the result. Call after `reach`, once the fingerprint matched."""
        if self._server is None or self._pem is None:
            raise PairingError("Connect to the server first.")
        name = (device or "").strip() or self.cfg.device
        try:
            token = pair(self._server, code.strip(), name, self._pem)
        except ServerError as e:
            raise PairingError(f"The server said: {e}. Get a new code and try again.") from e
        except OSError as e:
            raise PairingError(f"Lost the connection to {self._server}: {e}") from e
        self.cfg.server, self.cfg.device = self._server, name
        self.cfg.dir.mkdir(parents=True, exist_ok=True)
        self.cfg.cert_path.write_text(self._pem, encoding="utf-8")
        self.cfg.save_token(token)
        self.cfg.save()
        return Paired(self._server, name, token, self._pem)
