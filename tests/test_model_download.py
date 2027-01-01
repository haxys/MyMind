"""Choosing a model the model server doesn't have: it's downloaded, tried, and only then used."""

from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from conftest import wait_for
from fake_ollama import GB, fake_ollama
from mymind.config import Config
from mymind.server.app import create_app
from mymind.server.auth import Devices

OLD = "llama3.2:3b"
TYPED = "unsloth/gemma-4-E4B-it-GGUF"
NEW = f"hf.co/{TYPED}"


@pytest.fixture
def ollama():
    with fake_ollama() as server:
        server.have.add(OLD)
        yield server


@pytest.fixture
def client(cfg, ollama):
    cfg.llm = replace(cfg.llm, backend="openai", base_url=ollama.url, model=OLD)
    with TestClient(create_app(cfg, watch=False), base_url="https://testserver") as c:
        code = Devices(cfg.state_dir).new_code()
        token = c.post("/api/pair", json={"code": code, "device": "download test"}).json()["token"]
        c.headers["Authorization"] = f"Bearer {token}"
        yield c


def _save(client, **changes):
    return client.put("/api/settings", json={"changes": {k.replace("__", "."): v for k, v in changes.items()}})


def _download(client):
    return client.get("/api/settings").json()["download"]


def _model(client):
    return client.get("/api/status").json()["llm"]


def _ended(client):
    assert wait_for(lambda: _download(client)["state"] not in ("downloading", "trying"))
    return _download(client)


def test_a_hugging_face_model_is_downloaded_then_used_and_kept(cfg, client):
    assert _save(client, llm__model=TYPED).status_code == 200
    ended = _ended(client)
    assert ended["state"] == "done"
    assert "12.0 GB" in ended["message"]  # what it takes in memory, which its download size doesn't tell
    assert _model(client) == NEW
    assert Config.load(cfg.state_dir).llm.model == NEW


def test_while_it_downloads_progress_is_shown_and_the_old_model_is_used(client, ollama):
    ollama.finish.clear()
    _save(client, llm__model=TYPED)
    assert wait_for(lambda: _download(client)["done"] > 0)
    shown = _download(client)
    assert (shown["state"], shown["model"], shown["done"], shown["total"]) == ("downloading", NEW, 2.5 * GB, 5 * GB)
    assert _model(client) == OLD


def test_a_download_can_be_cancelled(cfg, client, ollama):
    ollama.finish.clear()
    _save(client, llm__model=TYPED)
    assert client.delete("/api/settings/download").status_code == 200
    assert _ended(client)["state"] == "cancelled"
    assert ollama.hung_up.wait(5)  # which stops Ollama's download too
    assert _model(client) == OLD


def test_another_model_has_to_wait_for_the_download_but_other_settings_dont(client, ollama):
    ollama.finish.clear()
    _save(client, llm__model=TYPED)
    refused = _save(client, llm__model="qwen3:4b")
    assert refused.status_code == 400
    assert NEW in refused.json()["detail"]
    assert _save(client, tts__voice="Samantha").status_code == 200


def test_other_settings_saved_with_the_model_apply_at_once(cfg, client, ollama):
    ollama.finish.clear()
    _save(client, llm__model=TYPED, tts__voice="Samantha")
    assert Config.load(cfg.state_dir).tts.voice == "Samantha"


@pytest.mark.parametrize(
    ("typed", "error", "said"),
    [
        (TYPED, 'pull model manifest: 400: {"error":"Repository is not GGUF or is not compatible"}', "GGUF"),
        (TYPED, 'pull model manifest: 400: {"error":"The specified tag is not a valid quantization"}', "version"),
        (TYPED, 'pull model manifest: 400: {"error":"This repository only contains sharded GGUF"}', "several files"),
        (TYPED, 'pull model manifest: realm host "" does not match original host "hf.co"', "private"),
        (TYPED, 'pull model manifest: 401: {"error":"Invalid username or password."}', "private"),
        ("gema4", "pull model manifest: file does not exist", "no model"),
        ("gema4", "no space left on device", "no space left on device"),  # anything else: in Ollama's words
    ],
)
def test_a_model_that_cant_be_downloaded_says_why_and_the_old_one_stays(client, ollama, typed, error, said):
    ollama.cant_pull = {NEW: error, "gema4": error}
    _save(client, llm__model=typed)
    ended = _ended(client)
    assert ended["state"] == "failed"
    assert said in ended["message"]
    assert _model(client) == OLD


def test_a_downloaded_model_that_wont_run_says_why_and_the_old_one_stays(client, ollama):
    ollama.cant_run[NEW] = "model requires more system memory (30.0 GiB) than is available (9.0 GiB)"
    _save(client, llm__model=TYPED)
    ended = _ended(client)
    assert ended["state"] == "failed"
    assert "requires more system memory" in ended["message"]
    assert f"ollama rm {NEW}" in ended["message"]  # it takes up space until then
    assert _model(client) == OLD


@pytest.mark.parametrize("answer", ["Sure! I'm ready.", "{}", '{"ready": "yes, I am"}'])
def test_a_model_that_doesnt_keep_to_the_format_asked_for_is_refused(client, ollama, answer):
    ollama.answers = answer
    _save(client, llm__model=TYPED)
    assert _ended(client)["state"] == "failed"
    assert _model(client) == OLD


def test_a_model_that_is_there_is_used_at_once(client, ollama):
    ollama.have.add(f"{NEW}:latest")
    assert _save(client, llm__model=TYPED).json()["download"] is None
    assert _model(client) == NEW


def test_an_embedding_model_can_be_downloaded_too(cfg, client, ollama):
    _save(client, embedding__backend="openai", embedding__base_url=ollama.url, embedding__model="nomic-ai/nomic-GGUF")
    assert _ended(client)["state"] == "done"
    assert Config.load(cfg.state_dir).embedding.model == "hf.co/nomic-ai/nomic-GGUF"


def test_another_model_server_gets_the_name_as_typed(client, ollama):
    ollama.only_openai = True  # it can't be asked to download, and may name its models this way itself
    refused = _save(client, llm__model=TYPED)
    assert refused.status_code == 400
    assert f'"{TYPED}" not found' in refused.json()["detail"]
    ollama.have.add(f"{TYPED}:latest")
    assert _save(client, llm__model=TYPED).status_code == 200
    assert _model(client) == TYPED
