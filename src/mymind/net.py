"""Network names shared by the server and the client (no dependencies, so a client-only install has it)."""

from __future__ import annotations

DEFAULT_PORT = 8443
ALL_INTERFACES = "0.0.0.0"  # noqa: S104 - the server is meant to be reachable on the home network
LOOPBACK = frozenset({"127.0.0.1", "localhost", "::1"})  # this computer only
WILDCARDS = frozenset({"", ALL_INTERFACES, "::"})  # every interface, this computer's included


def this_computer_only(host: str) -> bool:
    """A server listening here can't be reached from another computer."""
    return host in LOOPBACK


def reach_here(host: str) -> str:
    """The address to reach, from this computer, a server listening on `host`."""
    return "127.0.0.1" if host in LOOPBACK | WILDCARDS else host


def network_name() -> str:
    """This computer's name on the home network, before ".local" (what the server announces itself as). On macOS
    that is its Local Hostname, which can differ from the hostname."""
    import platform
    import socket
    import subprocess

    if platform.system() == "Darwin":  # pragma: no cover - macOS only
        try:
            asked = ["scutil", "--get", "LocalHostName"]
            name = subprocess.run(asked, capture_output=True, text=True, timeout=5, check=False).stdout.strip()  # noqa: S603 - a system tool, fixed arguments
        except (OSError, subprocess.TimeoutExpired):
            name = ""
        if name:
            return name
    return socket.gethostname().split(".")[0] or "mymind"
