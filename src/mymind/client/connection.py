"""Talking to the server: certificate pinning, pairing, and the streaming capture session."""

from __future__ import annotations

import contextlib
import json
import ssl
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from urllib.parse import urlparse

import numpy as np

REPLY_WAIT_S = 90.0  # a question may wait for the model twice: to be understood, then answered


class ServerError(Exception):
    pass


def _host_port(url: str) -> tuple[str, int]:
    u = urlparse(url)
    if u.scheme != "https":
        raise ValueError("server URL must start with https://")
    return u.hostname or "localhost", u.port or 443


def fetch_server_cert(url: str, timeout: float = 5.0) -> str:
    """Get the server's certificate without trusting it yet (trust-on-first-use, confirmed by fingerprint)."""
    host, port = _host_port(url)
    return ssl.get_server_certificate((host, port), timeout=timeout)


def pinned_context(cert_pem: str) -> ssl.SSLContext:
    """Trust exactly this certificate and nothing else. Hostname checks are off because the pin is stricter:
    the server is accepted only if it presents this very certificate, whatever name it is reached by."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.load_verify_locations(cadata=cert_pem)
    return ctx


def pair(url: str, code: str, device: str, cert_pem: str, timeout: float = 10.0) -> str:
    import httpx

    r = httpx.post(
        url.rstrip("/") + "/api/pair",
        json={"code": code.replace(" ", ""), "device": device},
        verify=pinned_context(cert_pem),
        timeout=timeout,
    )
    if r.status_code != 200:
        raise ServerError(r.json().get("detail", r.text))
    return str(r.json()["token"])


@dataclass(frozen=True)
class Server:
    """The paired server: where it is, this device's token, and the certificate it must present."""

    url: str
    token: str
    cert_pem: str

    def status(self, timeout: float = 5.0) -> dict[str, Any]:
        return self._call("GET", "/api/status", timeout=timeout)

    def say(self, text: str, timeout: float = REPLY_WAIT_S) -> dict[str, Any]:
        """Send typed text as if it were spoken; returns the reply and, for a question, the cards found.
        (A model may take a while on its first call.)"""
        return self._call("POST", "/api/text", timeout=timeout, body={"text": text})

    def ask(self, question: str, timeout: float = REPLY_WAIT_S) -> dict[str, Any]:
        """Only ask: the answer, the cards found and how it was answered. Nothing asked is ever saved."""
        return self._call("POST", "/api/ask", timeout=timeout, body={"text": question})

    def capture(self, open_timeout: float = 3.0) -> CaptureSession:
        """Open a push-to-talk capture."""
        return CaptureSession(self, open_timeout)

    def _call(self, method: str, path: str, *, timeout: float, body: dict[str, Any] | None = None) -> dict[str, Any]:
        import httpx

        r = httpx.request(
            method,
            self.url.rstrip("/") + path,
            json=body,
            headers={"Authorization": f"Bearer {self.token}"},
            verify=pinned_context(self.cert_pem),
            timeout=timeout,
        )
        if r.status_code != 200:
            raise ServerError(r.json().get("detail", r.text))
        data: dict[str, Any] = r.json()
        return data


@dataclass
class Event:
    type: str  # transcript | reply | audio | done | error
    text: str = ""
    audio: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    sample_rate: int = 0
    data: dict[str, Any] = field(default_factory=dict)


class CaptureSession:
    """One push-to-talk capture: audio is streamed while you speak, the reply streams back afterwards."""

    def __init__(self, server: Server, open_timeout: float = 3.0):
        from websockets.sync.client import connect

        u = urlparse(server.url)
        ws_url = f"wss://{u.hostname}:{u.port or 443}/api/capture"
        self._ctx = connect(
            ws_url,
            ssl=pinned_context(server.cert_pem),
            open_timeout=open_timeout,
            additional_headers={"Authorization": f"Bearer {server.token}"},
            max_size=16 * 1024 * 1024,
        )
        self.ws = self._ctx.__enter__()
        self._closed = False

    def start(self, spoken_at: datetime | None = None, sample_rate: int = 16000, *, speak: bool = True) -> None:
        self.ws.send(
            json.dumps(
                {
                    "type": "start",
                    "sample_rate": sample_rate,
                    "format": "pcm_s16le",
                    "spoken_at": (spoken_at or datetime.now().astimezone()).isoformat(),
                    "speak": speak,
                }
            )
        )

    def send_audio(self, pcm16: bytes) -> None:
        self.ws.send(pcm16)

    def cancel(self) -> None:
        try:
            self.ws.send(json.dumps({"type": "cancel"}))
        finally:
            self.close()

    def finish(self, timeout: float = REPLY_WAIT_S) -> Iterator[Event]:
        """Signal the end of speech, then yield the server's events as they arrive."""
        self.ws.send(json.dumps({"type": "end"}))
        pending_audio: dict[str, Any] | None = None
        try:
            while True:
                msg = self.ws.recv(timeout=timeout)
                if isinstance(msg, bytes):
                    sr = (pending_audio or {}).get("sample_rate", 22050)
                    pcm = np.frombuffer(msg, dtype="<i2").astype(np.float32) / 32768.0
                    yield Event("audio", audio=pcm, sample_rate=sr, data=pending_audio or {})
                    pending_audio = None
                    continue
                data = json.loads(msg)
                kind = data.get("type")
                if kind == "audio":
                    pending_audio = data
                elif kind in ("transcript", "reply"):
                    yield Event(kind, text=data.get("text", ""), data=data)
                elif kind == "error":
                    yield Event("error", text=data.get("message", "server error"), data=data)
                    return
                elif kind == "done":
                    yield Event("done", data=data)
                    return
        finally:
            self.close()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            with contextlib.suppress(Exception):
                self._ctx.__exit__(None, None, None)
