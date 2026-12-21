"""MyMind on one computer: setting up a server here, and pairing the client with it without a code.

This module joins the client and the server on the same computer, so it is the one place that knows both."""

from __future__ import annotations

import importlib.util
import logging
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .certs import fingerprint
from .client.config import ClientConfig
from .client.pairing import Paired, Pairing, PairingError
from .config import DEFAULT_VAULT, Config, ConfigError, default_state, tls_files
from .net import reach_here

if TYPE_CHECKING:
    from .autostart import Autostart, Job

log = logging.getLogger(__name__)

THIS_COMPUTER_ONLY = "127.0.0.1"  # a one-machine server isn't reachable from the network
SERVER_PACKAGES = ("fastapi", "uvicorn", "dulwich", "cryptography")


def server_log(state_dir: Path) -> Path:
    """Where a server started at login writes its output."""
    return state_dir / "logs" / "server.log"


def server_job(state_dir: Path) -> Job:
    """The server, started at login with these settings."""
    from . import autostart as auto

    return auto.job("mymind-server", ["--state", str(state_dir), "serve"], server_log(state_dir))


def server_installed() -> bool:
    """This copy of MyMind includes the server (installed with the `server` extra)."""
    return all(importlib.util.find_spec(name) is not None for name in SERVER_PACKAGES)


@dataclass(frozen=True)
class Initialized:
    config: Path
    vault: Path
    index: str
    cert: Path


def init_server(cfg: Config) -> Initialized:
    """Create the config (unless there is one), the vault with its history and index, and the certificate."""
    from .core.service import MemoryService
    from .server.tls import ensure_cert

    path = cfg.write_default()
    cfg = Config.load(cfg.state_dir)  # what runs is exactly what was written
    memory = MemoryService(cfg.vault, cfg.state_dir, history=cfg.history.enabled)
    stats = memory.scan()
    memory.close()
    cert, _ = ensure_cert(cfg.state_dir)
    return Initialized(path, cfg.vault, str(stats), cert)


def set_up_here(state_dir: Path, autostart: Autostart, vault: Path | None = None) -> Path:
    """Make sure a server is set up on this computer and starting (now and at login). Returns its state folder.

    A server already set up here keeps its settings; a new one listens on this computer only."""
    if not (state_dir / "config.toml").exists():
        where = vault or Path(DEFAULT_VAULT).expanduser()
        Config(state_dir=state_dir, vault=where, host=THIS_COMPUTER_ONLY).write_default()
    init_server(Config.load(state_dir))
    autostart.install(server_job(state_dir))
    return state_dir


LOCAL_WAIT_S = 120.0  # for a server just set up here to start


def server_answers(cfg: Config, wait_s: float = LOCAL_WAIT_S) -> bool:
    """Whether the server set up here is listening, waiting up to `wait_s` for it to start."""
    deadline = time.monotonic() + wait_s
    while True:
        try:
            with socket.create_connection((reach_here(cfg.host), cfg.port), timeout=2):
                return True
        except OSError:
            if time.monotonic() >= deadline:
                return False
            time.sleep(1)


_PAIRING_HERE = threading.Lock()


def server_here(state_dir: Path) -> bool:
    """Whether a MyMind server is set up on this computer, in `state_dir`: its settings and certificate are there (a
    folder alone, say one a command made on a client, doesn't count)."""
    return (state_dir / "config.toml").exists() and tls_files(state_dir)[0].exists()


def pair_on_this_machine(
    cfg: ClientConfig, state_dir: Path | None = None, wait_s: float = LOCAL_WAIT_S
) -> Paired | None:
    """Pair with a server running on this computer for this user, with no code to type or fingerprint to compare.

    Its state folder holds its certificate, so the server answering on its port is accepted only if it presents that
    very certificate; then a one-time code is made there and used at once. Returns None, having changed nothing, if
    there's no server here (or it doesn't answer within `wait_s`)."""
    from .server.auth import Devices

    state = Path(state_dir or default_state())
    cert = tls_files(state)[0]
    if not server_here(state):
        return None
    try:
        server = Config.load(state)
    except (ConfigError, OSError, ValueError) as e:
        log.info("the server's settings here can't be read: %s", e)
        return None
    host = reach_here(server.host)
    pairing = Pairing(cfg)
    before = cfg.server
    deadline = time.monotonic() + wait_s
    while True:
        try:
            found = pairing.reach(f"{host}:{server.port}")
            break
        except PairingError:
            if time.monotonic() >= deadline:
                log.info("no server answering on this computer at %s:%s", host, server.port)
                return None
            time.sleep(2)
    if found != fingerprint(cert.read_text(encoding="utf-8")):
        log.warning("something other than this computer's MyMind server is on port %s; not pairing", server.port)
        return None
    with _PAIRING_HERE:  # the page and the background check may both try: one code at a time
        if cfg.server != before:
            return None  # paired meanwhile
        return pairing.finish(Devices(state).new_code())


NO_SERVER_HERE = (
    "This copy of MyMind has only the client. To run everything on this computer, install the server too (the "
    "setup script without `client`; from source, uv sync --extra server --extra client) and choose this again."
)


class ThisComputer:
    """MyMind on this computer only: pair with the server here, setting one up and starting it if need be."""

    def __init__(  # noqa: PLR0913 - keyword-only injection points, for running without the real system
        self,
        cfg: ClientConfig,
        state_dir: Path | None = None,
        *,
        autostart: Any = None,
        vault: Path | None = None,
        can_run_server: Callable[[], bool] | None = None,
        wait_s: float = LOCAL_WAIT_S,
    ):
        self.cfg = cfg
        self.state = Path(state_dir or default_state())
        self.autostart = autostart  # None: this system's own (see mymind.autostart)
        self.vault = vault  # for a new server; None: the default
        self.can_run_server = can_run_server
        self.wait_s = wait_s

    def pair(self, wait_s: float = 0) -> Paired | None:
        return pair_on_this_machine(self.cfg, self.state, wait_s=wait_s)

    def start_server(self) -> None:
        """Set up a server here if there's none, and start it now and at login. Raises PairingError if this copy
        of MyMind can't run one."""
        if not (self.can_run_server or server_installed)():
            raise PairingError(NO_SERVER_HERE)
        if self.autostart is None:
            from .autostart import for_this_system

            self.autostart = for_this_system()
        set_up_here(self.state, self.autostart, self.vault)

    @property
    def log(self) -> Path:
        return server_log(self.state)
