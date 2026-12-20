"""Finding MyMind servers on the home network (mDNS / DNS-SD, as printers and AirPlay do; no internet needed).

A server announces `_mymind._tcp` with its port and certificate fingerprint. An announcement proves nothing (anyone
on the network can announce anything), so it only saves typing an address: pairing still compares fingerprints, and
the client still pins the certificate. A paired client also uses it to follow its server to a new address, matching
the certificate it already trusts.
"""

from __future__ import annotations

import logging
import socket
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .net import network_name

log = logging.getLogger(__name__)

SERVICE = "_mymind._tcp.local."
LOOK_S = 3.0


@dataclass(frozen=True)
class Found:
    name: str  # "MyMind on <computer>"
    address: str  # host:port, as the pairing page takes it
    fingerprint: str  # as announced: unproven until compared or pinned
    version: str


def _compact(fingerprint: str) -> str:
    return fingerprint.replace(" ", "").upper()


def _zeroconf(interfaces: Sequence[str] | None) -> Any:
    from zeroconf import InterfaceChoice, IPVersion, Zeroconf

    if interfaces:
        return Zeroconf(interfaces=list(interfaces), ip_version=IPVersion.V4Only)
    return Zeroconf(interfaces=InterfaceChoice.All, ip_version=IPVersion.V4Only)


def own_addresses() -> list[str]:
    import ifaddr  # comes with zeroconf

    return [
        str(ip.ip)
        for adapter in ifaddr.get_adapters()
        for ip in adapter.ips
        if isinstance(ip.ip, str) and not ip.ip.startswith(("127.", "169.254."))
    ]


class Announcer:
    """The server saying where it is, while it runs."""

    def __init__(
        self, port: int, fingerprint: str, version: str, addresses: Sequence[str] | None = None, name: str = ""
    ):
        host = network_name()
        self.name = name or f"MyMind on {host}"
        self.port = port
        self.fingerprint = fingerprint
        self.version = version
        self.addresses = list(addresses) if addresses else None  # None: every address of this computer
        self._host = host
        self._zc: Any = None
        self._info: Any = None

    def start(self) -> Announcer:
        from zeroconf import ServiceInfo

        addresses = self.addresses or own_addresses()
        self._zc = _zeroconf(self.addresses)
        self._info = ServiceInfo(
            SERVICE,
            f"{self.name}.{SERVICE}",
            addresses=[socket.inet_aton(a) for a in addresses],
            port=self.port,
            properties={"fp": _compact(self.fingerprint), "v": self.version},
            server=f"{self._host}.local.",
        )
        self._zc.register_service(self._info, allow_name_change=True)
        log.info("announcing %r on the network at %s port %s", self.name, ", ".join(addresses), self.port)
        return self

    def stop(self) -> None:
        if self._zc:
            self._zc.unregister_service(self._info)
            self._zc.close()
            self._zc = None


def look(seconds: float = LOOK_S, interfaces: Sequence[str] | None = None) -> list[Found]:
    """The MyMind servers that answer on the network within `seconds`, by name."""
    from zeroconf import ServiceBrowser, ServiceListener

    found: dict[str, Found] = {}
    lock = threading.Lock()

    class Listener(ServiceListener):
        def add_service(self, zc: Any, type_: str, name: str) -> None:
            info = zc.get_service_info(type_, name, timeout=int(seconds * 1000))
            if not info or not info.parsed_addresses():
                return
            props = {k.decode(): (v or b"").decode() for k, v in info.properties.items()}
            shown = name.removesuffix("." + SERVICE)
            fp = props.get("fp", "")
            with lock:
                found[name] = Found(
                    shown,
                    f"{info.parsed_addresses()[0]}:{info.port}",
                    " ".join(fp[i : i + 4] for i in range(0, len(fp), 4)),
                    props.get("v", ""),
                )

        def update_service(self, zc: Any, type_: str, name: str) -> None:
            self.add_service(zc, type_, name)

        def remove_service(self, zc: Any, type_: str, name: str) -> None:
            with lock:
                found.pop(name, None)

    zc = _zeroconf(interfaces)
    try:
        browser = ServiceBrowser(zc, SERVICE, Listener())
        time.sleep(seconds)
        browser.cancel()
    finally:
        zc.close()
    with lock:
        return sorted(found.values(), key=lambda f: f.name)


def pick(fingerprint: str, servers: Sequence[Found]) -> str | None:
    """The address (host:port) of the server announcing this certificate fingerprint, however it's spaced."""
    want = _compact(fingerprint)
    return next((f.address for f in servers if _compact(f.fingerprint) == want), None)


def find(fingerprint: str, seconds: float = LOOK_S, interfaces: Sequence[str] | None = None) -> str | None:
    """Where the server with this certificate fingerprint is now (host:port), if it's announcing itself."""
    return pick(fingerprint, look(seconds, interfaces))
