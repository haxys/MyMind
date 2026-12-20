"""The paired server as this device sees it: whether it answers, and finding it again (or a first one)."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from enum import Enum
from typing import TYPE_CHECKING

from .config import ClientConfig
from .connection import Server, ServerError

if TYPE_CHECKING:
    from .pairing import Paired

log = logging.getLogger(__name__)

UNPAIRED = "This device was unpaired on the server. Pair again from the menu."
NOT_PAIRED = "Not paired with a server yet. Choose Pair with a server… in the menu."


class Reach(Enum):
    UP = "up"
    DOWN = "down"  # no answer: try again later
    REFUSED = "refused"  # it answered and said no: pairing again will help, retrying won't


class Backoff:
    """Waits that double, from `first` up to `most`."""

    def __init__(self, first: float, most: float):
        self.first, self.most = first, most
        self.wait = first

    def next(self) -> float:
        wait = self.wait
        self.wait = min(self.wait * 2, self.most)
        return wait

    def reset(self) -> None:
        self.wait = self.first

    @property
    def at_most(self) -> bool:
        return self.wait >= self.most


class ServerLink:
    def __init__(
        self,
        cfg: ClientConfig,
        token: str,
        cert_pem: str,
        *,
        pair_here: Callable[[], Paired | None] | None = None,
        find_server: Callable[[str], str | None] | None = None,
    ):
        """`token` and `cert_pem` are empty until paired. `pair_here` pairs with a server on this computer, if there
        is one; `find_server` finds the server announcing a certificate fingerprint (host:port), if it moved."""
        self.cfg = cfg
        self.token = token
        self.cert_pem = cert_pem
        self.pair_here = pair_here
        self.find_server = find_server
        self.problem = "" if token else NOT_PAIRED  # why the server can't be used, if you must fix it
        self.backup_warning = ""  # the server's, when its notes haven't been backed up lately
        self._lock = threading.Lock()

    @property
    def paired(self) -> bool:
        return bool(self.cfg.server and self.token)

    @property
    def server(self) -> Server:
        with self._lock:
            return Server(self.cfg.server, self.token, self.cert_pem)

    def use(self, url: str, token: str, cert_pem: str) -> None:
        with self._lock:
            self.cfg.server, self.token, self.cert_pem = url, token, cert_pem
            self.problem = ""

    def check(self) -> Reach:
        try:
            status = self.server.status()
        except ServerError as e:
            log.warning("server refused this device: %s", e)
            self.problem = UNPAIRED
            return Reach.REFUSED
        except Exception as e:  # noqa: BLE001 - any network failure means unreachable for now
            log.info("server unreachable: %s", e)
            return Reach.DOWN
        self.problem = ""
        backup = status.get("backup") or {}
        self.backup_warning = str(backup.get("advice", "")) if backup.get("due") else ""
        return Reach.UP

    def pair_with_this_computer(self) -> bool:
        """Not paired yet: pair with a server on this computer if one has appeared."""
        found = self.pair_here() if self.pair_here else None
        if found is None:
            return False
        log.info("paired with the server on this computer as %r", found.device)
        self.use(found.server, found.token, found.cert_pem)
        return True

    def follow(self) -> bool:
        """Gone for a while: look for the server announcing the certificate this device trusts, at a new address.
        Returns True if it moved (the new address is saved)."""
        if not self.find_server or not self.cert_pem:
            return False
        from ..certs import fingerprint
        from .pairing import server_url

        try:
            moved = self.find_server(fingerprint(self.cert_pem))
        except Exception as e:  # noqa: BLE001 - no multicast where we are: keep retrying the old address
            log.info("couldn't look for the server on the network: %s", e)
            return False
        if not moved or server_url(moved) == self.cfg.server:
            return False
        log.info("the server moved from %s to %s", self.cfg.server, server_url(moved))
        with self._lock:
            self.cfg.server = server_url(moved)
        self.cfg.save_token(self.token)  # the token is kept per server address
        self.cfg.save()
        return True
