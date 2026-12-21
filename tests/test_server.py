import json
import threading

import numpy as np
import pytest
from fastapi.testclient import TestClient

from conftest import TlsServer
from mymind.config import AudioConfig
from mymind.server.app import create_app
from mymind.server.auth import Devices
from mymind.speech.audio import SAMPLE_RATE, decode_audio, float_to_pcm16
from mymind.speech.stt import DummySTT


@pytest.fixture
def client(cfg):
    with TestClient(create_app(cfg, watch=False)) as c:
        yield c


def _token(cfg, client):
    code = Devices(cfg.state_dir).new_code()
    r = client.post("/api/pair", json={"code": code, "device": "test-laptop"})
    assert r.status_code == 200
    return r.json()["token"]


def speech(seconds=1.5):
    t = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    return float_to_pcm16(0.3 * np.sin(2 * np.pi * 220 * t))


def test_health_is_open_everything_else_needs_pairing(client):
    assert client.get("/api/health").json()["ok"]
    assert client.get("/api/status").status_code == 401
    assert client.get("/api/find?q=x", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.post("/api/pair", json={"code": "000000", "device": "x"}).status_code == 403


def test_status_and_find(cfg, client):
    h = {"Authorization": f"Bearer {_token(cfg, client)}"}
    st = client.get("/api/status", headers=h).json()
    assert st["device"] == "test-laptop"
    assert st["stt"] == "dummy"
    assert st["degraded"] == []
    assert st["embedding"] == "none (keyword search only)"
    r = client.get("/api/find", params={"q": "paella"}, headers=h).json()
    assert r["results"][0]["id"] == "test-a24"


def test_ask_me_something_asks_about_a_gap_in_the_vault(cfg, client):
    h = {"Authorization": f"Bearer {_token(cfg, client)}"}
    body = client.post("/api/text", json={"text": "Ask me something."}, headers=h).json()
    assert body["reply"].startswith("How did you meet ")
    assert body["asks"] is True
    assert body["waits_s"] == cfg.interview.wait_s


def test_a_typed_question_is_answered_from_the_vault(cfg, client):
    h = {"Authorization": f"Bearer {_token(cfg, client)}"}
    body = client.post("/api/text", json={"text": "Who made paella?"}, headers=h).json()
    assert "paella" in body["reply"].lower()
    assert body["asks"] is False
    top = body["matches"][0]
    assert "paella" in top["title"].lower()
    assert set(top) >= {"title", "path", "date", "similarity", "found_by"}


def test_an_asked_question_is_answered_and_shows_how(cfg, client):
    h = {"Authorization": f"Bearer {_token(cfg, client)}"}
    body = client.post("/api/ask", json={"text": "Who made paella?"}, headers=h).json()
    assert "paella" in body["reply"].lower()
    assert "paella" in body["matches"][0]["title"].lower()
    assert body["how"]


def test_what_is_asked_is_never_saved(cfg, client):
    h = {"Authorization": f"Bearer {_token(cfg, client)}"}
    notes = sorted(cfg.vault.rglob("*.md"))
    body = client.post("/api/ask", json={"text": "remember that the spare key is under the blue pot"}, headers=h)
    assert body.status_code == 200
    assert sorted(cfg.vault.rglob("*.md")) == notes


def test_asking_needs_pairing(client):
    assert client.post("/api/ask", json={"text": "Who made paella?"}).status_code == 401


def _capture(client, token):
    with client.websocket_connect("/api/capture", headers={"Authorization": f"Bearer {token}"}) as ws:
        ws.send_text(
            json.dumps(
                {"type": "start", "sample_rate": 16000, "format": "pcm_s16le", "spoken_at": "2026-12-19T10:00:00-05:00"}
            )
        )
        pcm = speech()
        for i in range(0, len(pcm), 3200):
            ws.send_bytes(pcm[i : i + 3200])
        ws.send_text(json.dumps({"type": "end"}))
        msgs = []
        while True:
            m = ws.receive()
            if m.get("bytes"):
                msgs.append(("bytes", len(m["bytes"])))
                continue
            data = json.loads(m["text"])
            msgs.append(data)
            if data["type"] == "done":
                return msgs


def test_voice_round_trip_keeps_no_recording(cfg, client):
    msgs = _capture(client, _token(cfg, client))
    assert msgs[0] == {"type": "transcript", "text": "remember that Sam recommended Piranesi"}
    assert msgs[1] == {
        "type": "reply",
        "text": "Saved: Sam recommended Piranesi.",
        "asks": False,
        "waits_s": None,
        "matches": [],
    }
    assert any(isinstance(m, tuple) and m[1] > 0 for m in msgs)  # reply audio arrived
    done = msgs[-1]
    assert done["timings"]["audio_s"] == 1.5
    assert "stt_ms" in done["timings"]
    assert done["audio_saved"] is None
    assert not (cfg.vault / "audio").exists()  # nothing written anywhere in the vault


def test_hidden_opt_in_keeps_recordings(cfg, tmp_path):
    from conftest import wait_for

    cfg.audio = AudioConfig(keep=True)
    with TestClient(create_app(cfg, watch=False)) as client:
        done = _capture(client, _token(cfg, client))[-1]
    saved = cfg.vault / done["audio_saved"]
    assert wait_for(saved.exists)
    assert saved.name.startswith("2026-12-19-100000-test-laptop")
    assert saved.suffix == ".opus"
    audio, sr = decode_audio(saved.read_bytes())
    assert sr == 16000
    assert abs(audio.size / sr - 1.5) < 0.1


def test_capture_rejects_unpaired_and_bad_format(cfg, client):
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect) as e, client.websocket_connect("/api/capture") as ws:
        ws.receive()
    assert e.value.code == 4401
    token = _token(cfg, client)
    with client.websocket_connect("/api/capture", headers={"Authorization": f"Bearer {token}"}) as ws:
        ws.send_text(json.dumps({"type": "start", "sample_rate": 44100}))
        assert ws.receive_json()["type"] == "error"


def test_short_or_silent_capture_is_not_misheard(cfg, client):
    token = _token(cfg, client)
    with client.websocket_connect("/api/capture", headers={"Authorization": f"Bearer {token}"}) as ws:
        ws.send_text(json.dumps({"type": "start"}))
        ws.send_bytes(speech(0.1))  # a too-short tap
        ws.send_text(json.dumps({"type": "end"}))
        assert ws.receive_json() == {"type": "transcript", "text": ""}
        assert ws.receive_json()["text"] == "I didn't catch that."


class SlowToLoad(DummySTT):
    """A speech model that takes its time loading (the first one is a download)."""

    def __init__(self, cfg, loaded):
        super().__init__(cfg)
        self.loaded = loaded

    def load(self):
        self.loaded.wait(30)


def test_the_server_answers_while_speech_is_still_loading(cfg):
    loaded = threading.Event()
    server = TlsServer(cfg, stt=SlowToLoad(cfg.stt, loaded))
    try:
        server.start()  # fails if it isn't answering within seconds
    finally:
        loaded.set()
        server.stop()
