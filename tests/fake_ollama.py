"""A stand-in Ollama: lists, downloads, loads and answers, as the real one does over HTTP."""

import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

GB = 10**9
SIZE = 5 * GB  # of every download


class FakeOllama:
    def __init__(self, url):
        self.url = url  # as MyMind is given it
        self.have: set[str] = set()
        self.cant_pull: dict[str, str] = {}  # Ollama's own error, by model
        self.cant_run: dict[str, str] = {}
        self.answers = '{"ready": true}'  # what every model says
        self.only_openai = False  # another model server, without Ollama's own API
        self.in_memory = 12 * GB  # a loaded model's size
        self.finish = threading.Event()  # downloads stop half way until this is set
        self.finish.set()
        self.hung_up = threading.Event()  # a download was broken off by MyMind


@contextmanager
def fake_ollama():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/v1/models":
                self._json({"data": [{"id": name} for name in ollama.have]})
            elif self.path == "/api/version" and not ollama.only_openai:
                self._json({"version": "0.33.3"})
            elif self.path == "/api/ps" and not ollama.only_openai:
                self._json({"models": [{"name": name, "size": ollama.in_memory} for name in ollama.have]})
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            name = body["model"]
            tagged = name if ":" in name else f"{name}:latest"
            if self.path == "/api/pull" and not ollama.only_openai:
                self._pull(name, tagged)
            elif tagged not in ollama.have:
                self._json({"error": {"message": f'model "{name}" not found'}}, 404)
            elif name in ollama.cant_run:
                self._json({"error": {"message": ollama.cant_run[name]}}, 500)
            elif self.path == "/v1/embeddings":
                self._json({"data": [{"index": i, "embedding": [1.0, 0.0]} for i in range(len(body["input"]))]})
            else:
                self._json({"choices": [{"message": {"content": ollama.answers}, "finish_reason": "stop"}]})

        def _pull(self, name, tagged):
            self.send_response(200)
            self.end_headers()
            self._line({"status": "pulling manifest"})
            if error := ollama.cant_pull.get(name):
                self._line({"error": error})
                return
            try:
                while True:
                    self._line({"status": "pulling abc", "digest": "abc", "total": SIZE, "completed": SIZE // 2})
                    if ollama.finish.wait(0.02):
                        break
            except OSError:
                ollama.hung_up.set()
                return
            ollama.have.add(tagged)
            self._line({"status": "success"})

        def _line(self, data):
            self.wfile.write(json.dumps(data).encode() + b"\n")
            self.wfile.flush()

        def _json(self, data, status=200):
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    ollama = FakeOllama(f"http://127.0.0.1:{server.server_port}/v1")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield ollama
    finally:
        ollama.finish.set()
        server.shutdown()
        server.server_close()
