"""Each paired device speaks its own language; the server's `stt.language` is the default (design §8.1)."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from mymind.nlu.parser import Parser
from mymind.nlu.phrasebook import PhraseBook, phrases_for
from mymind.server.app import create_app
from mymind.server.auth import Devices
from mymind.speech.audio import SAMPLE_RATE
from mymind.speech.stt import DummySTT

GERMAN = PhraseBook.from_yaml(r"""
- intent: remember
  patterns: ['^merk dir,?\s+dass\s+(?P<text>\S.*)$']
- intent: undo
  words: [mach das rückgängig]
""")


SPEECH = np.zeros(SAMPLE_RATE * 2, dtype=np.float32)


class HearingSTT(DummySTT):
    """Hears the configured text, and notes the language it was asked to listen for."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.languages = []

    def transcribe(self, audio, hints=None, language=None):
        self.languages.append(language)
        return super().transcribe(audio, hints, language)


@pytest.fixture
def stt(cfg):
    return HearingSTT(cfg.stt)


@pytest.fixture
def client(cfg, stt):
    parser = Parser(None, phrasebook=lambda language: GERMAN if language == "de" else phrases_for(language))
    with TestClient(create_app(cfg, stt=stt, parser=parser, watch=False)) as c:
        yield c


def _pair(cfg, client, name):
    code = Devices(cfg.state_dir).new_code()
    token = client.post("/api/pair", json={"code": code, "device": name}).json()["token"]
    return {"Authorization": f"Bearer {token}"}


def _language(client, h, device, language):
    return client.put(f"/api/devices/{device}/language", json={"language": language}, headers=h)


def test_a_device_can_be_given_its_own_language(cfg, client):
    cfg.stt.model = "small"
    h = _pair(cfg, client, "kitchen")
    assert _language(client, h, "kitchen", "de").status_code == 200
    listed = {d["name"]: d for d in client.get("/api/devices", headers=h).json()["devices"]}
    assert listed["kitchen"]["language"] == "de"


def test_a_device_with_its_own_language_is_understood_in_it(cfg, client):
    cfg.stt.model = "small"
    german, english = _pair(cfg, client, "kitchen"), _pair(cfg, client, "office")
    _language(client, german, "kitchen", "de")
    said = client.post("/api/text", json={"text": "Merk dir, dass der Schlüssel unter dem Topf liegt."}, headers=german)
    assert "not sure" not in said.json()["reply"]
    undone = client.post("/api/text", json={"text": "Mach das rückgängig"}, headers=german).json()["reply"]
    assert undone.startswith("Undone")
    assert client.post("/api/text", json={"text": "Mach das rückgängig"}, headers=english).json()["reply"] != undone


def test_speech_is_recognised_in_the_devices_language(cfg, client, stt):
    cfg.stt.model = "small"
    h = _pair(cfg, client, "kitchen")
    pipeline = client.app.state.services.pipeline
    pipeline.hear(SPEECH, "kitchen")
    _language(client, h, "kitchen", "de")
    pipeline.hear(SPEECH, "kitchen")
    assert stt.languages == [cfg.stt.language, "de"]


def test_an_empty_language_goes_back_to_the_servers(cfg, client):
    cfg.stt.model = "small"
    h = _pair(cfg, client, "kitchen")
    _language(client, h, "kitchen", "de")
    _language(client, h, "kitchen", "")
    listed = {d["name"]: d for d in client.get("/api/devices", headers=h).json()["devices"]}
    assert listed["kitchen"].get("language") is None


@pytest.mark.parametrize("bad", ["German", "d", "de-DE!", "x" * 9])
def test_a_language_must_be_a_language_code(cfg, client, bad):
    cfg.stt.model = "small"
    h = _pair(cfg, client, "kitchen")
    assert _language(client, h, "kitchen", bad).status_code == 422


def test_an_english_only_whisper_model_cant_listen_for_another_language(cfg, client):
    cfg.stt.model = "small.en"
    h = _pair(cfg, client, "kitchen")
    r = _language(client, h, "kitchen", "de")
    assert r.status_code == 409
    assert "small.en" in r.json()["detail"]


def test_an_unknown_device_has_no_language_to_set(cfg, client):
    cfg.stt.model = "small"
    h = _pair(cfg, client, "kitchen")
    assert _language(client, h, "attic", "de").status_code == 404
