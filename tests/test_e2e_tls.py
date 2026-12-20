"""Real HTTPS + WebSocket over TLS, exercising the client's pairing, pinning and streaming code."""

import ssl

import httpx
import numpy as np
import pytest

from mymind.certs import fingerprint
from mymind.client.connection import Server, ServerError, fetch_server_cert, pair
from mymind.server.auth import Devices
from mymind.server.tls import ensure_cert
from mymind.speech.audio import SAMPLE_RATE, float_to_pcm16


def test_pair_pin_and_stream(tls_server):
    url, cfg = tls_server
    pem = fetch_server_cert(url)
    server_cert, _ = ensure_cert(cfg.state_dir)  # the server's existing certificate
    assert fingerprint(pem) == fingerprint(server_cert.read_text())

    with pytest.raises(ServerError):
        pair(url, "000000", "laptop", pem)
    token = pair(url, Devices(cfg.state_dir).new_code(), "laptop", pem)
    assert Server(url, token, pem).status()["device"] == "laptop"

    s = Server(url, token, pem).capture()
    s.start()
    t = np.arange(SAMPLE_RATE * 2) / SAMPLE_RATE
    pcm = float_to_pcm16(0.3 * np.sin(2 * np.pi * 200 * t))
    for i in range(0, len(pcm), 3200):
        s.send_audio(pcm[i : i + 3200])
    events = list(s.finish())
    kinds = [e.type for e in events]
    assert kinds[:2] == ["transcript", "reply"]
    assert kinds[-1] == "done"
    assert "audio" in kinds
    audio = next(e for e in events if e.type == "audio")
    assert audio.sample_rate == 22050
    assert audio.audio.size > 0


def test_client_refuses_a_different_certificate(tls_server, tmp_path):
    url, _cfg = tls_server
    other_cert, _ = ensure_cert(tmp_path / "impostor")
    with pytest.raises((ssl.SSLError, httpx.ConnectError)) as e:
        Server(url, "whatever", other_cert.read_text()).status()
    assert "CERTIFICATE_VERIFY_FAILED" in str(e.value)
