"""Live settings: changed from the web UI, applied without a restart, and kept in config.toml."""

import tomllib
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from conftest import FakeEmbedder, free_port, wait_for
from mymind.config import Config, LlmConfig
from mymind.core.card import CardDraft
from mymind.core.service import MemoryService
from mymind.server.app import create_app
from mymind.server.auth import Devices


def _client(cfg, **kw):
    c = TestClient(create_app(cfg, watch=False, **kw), base_url="https://testserver")
    c.__enter__()
    code = Devices(cfg.state_dir).new_code()
    token = c.post("/api/pair", json={"code": code, "device": "settings test"}).json()["token"]
    c.headers["Authorization"] = f"Bearer {token}"
    return c


@pytest.fixture
def client(cfg):
    c = _client(cfg)
    yield c
    c.__exit__(None, None, None)


def _settings(client):
    return {s["key"]: s for s in client.get("/api/settings").json()["settings"]}


def _change(client, **changes):
    return client.put("/api/settings", json={"changes": {k.replace("__", "."): v for k, v in changes.items()}})


def test_the_settings_and_their_current_values_are_listed(cfg, client):
    body = client.get("/api/settings").json()
    shown = {s["key"]: s for s in body["settings"]}
    assert shown["llm.backend"]["value"] == "none"
    assert shown["llm.backend"]["choices"] == ["openai", "none"]
    assert shown["embedding.min_similarity"]["value"] == 0.55
    assert "say" in shown["tts.backend"]["choices"]
    assert body["needs_restart"]["vault"] == cfg.vault.as_posix()


def test_a_change_is_kept_in_config_toml_with_its_comments(cfg, client):
    assert _change(client, tts__voice="Samantha").status_code == 200
    assert Config.load(cfg.state_dir).tts.voice == "Samantha"
    assert "# MyMind server configuration" in cfg.config_path.read_text(encoding="utf-8")
    assert _settings(client)["tts.voice"]["value"] == "Samantha"


@pytest.mark.parametrize(
    "changes",
    [
        {"embedding.min_similarity": 1.5},
        {"embedding.min_similarity": "close"},
        {"llm.backend": "magic"},
        {"stt.backend": "magic"},
        {"vault": "elsewhere"},
        {"llm.model": 3},
        {"stt.model": "small.en", "stt.language": "de"},  # an English-only model can't hear German
    ],
)
def test_a_bad_value_is_refused_and_nothing_changes(cfg, client, changes):
    before = cfg.config_path.read_bytes()
    r = client.put("/api/settings", json={"changes": changes})
    assert r.status_code == 400
    assert r.json()["detail"]
    assert cfg.config_path.read_bytes() == before


def test_a_model_that_cant_be_reached_is_refused_and_the_old_one_stays(cfg, client):
    before = cfg.config_path.read_bytes()
    dead = f"http://127.0.0.1:{free_port()}/v1"
    r = client.put("/api/settings", json={"changes": {"llm.backend": "openai", "llm.base_url": dead}})
    assert r.status_code == 400
    assert cfg.config_path.read_bytes() == before
    assert client.get("/api/status").json()["llm"] == "none (rules only)"


def test_a_browser_needs_the_mymind_header_to_change_settings(cfg):
    with TestClient(create_app(cfg, watch=False), base_url="https://testserver") as browser:
        code = Devices(cfg.state_dir).new_code()
        browser.post("/api/login", json={"code": code, "device": "browser"})
        assert browser.put("/api/settings", json={"changes": {"tts.voice": "x"}}).status_code == 403
        assert browser.put("/api/settings", json={"changes": {"tts.voice": "x"}}, headers={"X-MyMind": "1"}).is_success


@pytest.fixture
def meaning(cfg, tmp_path):
    """A server whose search finds cards by meaning (with a stand-in embedding model)."""
    cfg.embedding = replace(cfg.embedding, min_similarity=0.2)  # the fake's similarities run low
    memory = MemoryService(tmp_path / "v2", tmp_path / "s2", history=False, embedder=FakeEmbedder())
    memory.remember(CardDraft(title="Saw Arrival", summary="Saw the film Arrival at the Roxie.", occurred="2026-12-16"))
    memory.remember(CardDraft(title="Fixed the gate", summary="Fixed the garden gate.", occurred="2026-12-15"))
    memory.embed_missing()
    c = _client(cfg, memory=memory)
    yield c
    c.__exit__(None, None, None)


def _ask(client, question):
    return client.post("/api/text", json={"text": question}).json()


def test_the_similarity_cutoff_applies_at_once(meaning):
    assert [m["title"] for m in _ask(meaning, "Which movie did I watch?")["matches"]] == ["Saw Arrival"]
    assert _change(meaning, embedding__min_similarity=0.99).status_code == 200
    assert _ask(meaning, "Which movie did I watch?")["matches"] == []


def test_turning_embeddings_off_applies_at_once(meaning):
    assert _change(meaning, embedding__backend="none").status_code == 200
    assert meaning.get("/api/status").json()["embedding"] == "none (keyword search only)"
    assert _ask(meaning, "Which movie did I watch?")["matches"] == []  # needs meaning
    assert _ask(meaning, "When did I fix the gate?")["matches"]  # keywords still work


def test_fixing_a_broken_part_clears_its_warning(cfg):
    cfg.llm = LlmConfig(backend="openai", base_url=f"http://127.0.0.1:{free_port()}/v1", timeout_s=1)
    c = _client(cfg)
    try:
        assert wait_for(lambda: any(d.startswith("llm") for d in c.get("/api/status").json()["degraded"]))
        assert _change(c, llm__backend="none").status_code == 200
        status = c.get("/api/status").json()
        assert status["llm"] == "none (rules only)"
        assert not any(d.startswith("llm") for d in status["degraded"])
        assert tomllib.loads(cfg.config_path.read_text(encoding="utf-8"))["llm"]["backend"] == "none"
    finally:
        c.__exit__(None, None, None)


def test_embeddings_that_cant_be_reached_are_refused(cfg, client):
    before = cfg.config_path.read_bytes()
    dead = f"http://127.0.0.1:{free_port()}/v1"
    r = client.put("/api/settings", json={"changes": {"embedding.backend": "openai", "embedding.base_url": dead}})
    assert r.status_code == 400
    assert cfg.config_path.read_bytes() == before
    assert client.get("/api/status").json()["embedding"] == "none (keyword search only)"
