"""The embedding client, against a stand-in OpenAI-compatible server."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import ClassVar

import pytest

from mymind.config import EmbedConfig
from mymind.nlu.embed import BATCH, EmbedError, OpenAICompatEmbedder, make_embedder


class _Handler(BaseHTTPRequestHandler):
    status = 200
    short = False  # reply with one vector too few
    received: ClassVar[list[dict]] = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.received.append({"path": self.path, "body": body})
        texts = body["input"][: -1 if self.short else None]
        data = [{"index": i, "embedding": [float(len(t)), 1.0]} for i, t in enumerate(texts)]
        payload = json.dumps({"data": list(reversed(data))}).encode()  # servers may return them in any order
        self.send_response(self.status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    _Handler.received, _Handler.status, _Handler.short = [], 200, False
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_one_vector_per_text_in_order(server):
    e = OpenAICompatEmbedder(server, "nomic-embed-text")
    assert e.embed(["a", "abc"]) == [[1.0, 1.0], [3.0, 1.0]]
    sent = _Handler.received[0]
    assert sent["path"] == "/v1/embeddings"
    assert sent["body"]["model"] == "nomic-embed-text"


def test_questions_and_cards_get_their_own_prefix(server):
    e = OpenAICompatEmbedder(server, "m", query_prefix="q: ", document_prefix="d: ")
    e.embed(["card"])
    e.embed(["question"], query=True)
    assert [r["body"]["input"] for r in _Handler.received] == [["d: card"], ["q: question"]]


def test_many_texts_are_sent_in_batches(server):
    texts = [f"card {i}" for i in range(BATCH + 3)]
    assert len(OpenAICompatEmbedder(server, "m").embed(texts)) == len(texts)
    assert [len(r["body"]["input"]) for r in _Handler.received] == [BATCH, 3]


@pytest.mark.parametrize(("status", "short"), [(500, False), (200, True)])
def test_failures_are_one_error_type(server, status, short):
    _Handler.status, _Handler.short = status, short
    with pytest.raises(EmbedError):
        OpenAICompatEmbedder(server, "m").embed(["a", "b"])


def test_an_unreachable_server_is_an_embed_error():
    with pytest.raises(EmbedError):
        OpenAICompatEmbedder("http://127.0.0.1:9/v1", "m", timeout_s=1).embed(["a"])


def test_config_chooses_the_embedder():
    assert make_embedder(EmbedConfig(backend="none")) is None
    assert make_embedder(EmbedConfig(model="nomic-embed-text")).name == "nomic-embed-text"
    with pytest.raises(ValueError, match="unknown embedding backend"):
        make_embedder(EmbedConfig(backend="cloud"))
