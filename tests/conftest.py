import plistlib
import re
import shutil
import socket
import threading
import time
from pathlib import Path

import pytest

from mymind.autostart import Status
from mymind.config import (
    Config,
    DiscoveryConfig,
    EmbedConfig,
    HistoryConfig,
    LlmConfig,
    SttConfig,
    TtsConfig,
    WatchConfig,
)
from mymind.core.service import MemoryService
from mymind.nlu.llm import LlmError
from mymind.testdata.seed import generate


@pytest.fixture(scope="session")
def seeded(tmp_path_factory) -> Path:
    """The sample vault, with its history begun and its index built, once for all tests: they get copies."""
    folder = tmp_path_factory.mktemp("seeded")
    generate(folder / "vault")
    m = MemoryService(folder / "vault", folder / "state")
    m.scan()
    m.close()
    return folder


@pytest.fixture
def vault(tmp_path, seeded) -> Path:
    return Path(shutil.copytree(seeded / "vault", tmp_path / "vault"))


@pytest.fixture
def memory(vault, tmp_path, seeded):
    """The sample vault, open."""
    m = MemoryService(vault, shutil.copytree(seeded / "state", tmp_path / "s"), commit_quiet_s=60)
    yield m
    m.close()


@pytest.fixture
def empty_memory(tmp_path):
    """A vault with nothing in it yet, and no history."""
    m = MemoryService(tmp_path / "vault", tmp_path / "s", history=False)
    yield m
    m.close()


@pytest.fixture
def cfg(tmp_path, vault, seeded) -> Config:
    c = Config(state_dir=Path(shutil.copytree(seeded / "state", tmp_path / "state")), vault=vault)
    c.stt = SttConfig(backend="dummy", text="remember that Sam recommended Piranesi")
    c.tts = TtsConfig(backend="dummy")
    c.llm = LlmConfig(backend="none")  # tests never reach for a real model
    c.embedding = EmbedConfig(backend="none")
    c.history = HistoryConfig(enabled=True, commit_quiet_s=0.2)
    c.watch = WatchConfig(quiet_s=0.2)
    c.discovery = DiscoveryConfig(announce=False)  # tests that announce say where
    c.write_default()
    return c


def wait_for(pred, timeout=5.0, step=0.05):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(step)
    return False


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TlsServer:
    """A real HTTPS server (uvicorn + self-signed cert) on a local port, which can be stopped and started again."""

    def __init__(self, cfg, announce=False, **parts):
        self.cfg = cfg
        self.parts = parts  # stt=, parser=…: passed to create_app
        self.port = free_port()
        self.url = f"https://127.0.0.1:{self.port}"
        self.announce = announce  # on the network (loopback only, in tests)
        self._server = None
        self._thread = None

    def start(self):
        import uvicorn

        from mymind.server.app import create_app
        from mymind.server.tls import ensure_cert

        cert, key = ensure_cert(self.cfg.state_dir)
        if self.announce:
            self.cfg.port = self.port
            self.cfg.discovery = DiscoveryConfig(announce=True)
        config = uvicorn.Config(
            create_app(self.cfg, watch=False, announce_on=["127.0.0.1"] if self.announce else None, **self.parts),
            host="127.0.0.1",
            port=self.port,
            ssl_certfile=str(cert),
            ssl_keyfile=str(key),
            log_level="warning",
        )
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()
        assert wait_for(lambda: self._server.started, 15), "server did not start"
        return self

    def stop(self):
        self._server.should_exit = True
        self._thread.join(10)


@pytest.fixture
def server(cfg):
    s = TlsServer(cfg).start()
    yield s
    if s._thread.is_alive():
        s.stop()


def listening_on(server) -> Path:
    """The server's config.toml names the port the test server really uses, as on the server's own computer;
    returns its state folder."""
    text = server.cfg.config_path.read_text()
    server.cfg.config_path.write_text(re.sub(r"(?m)^port\s*=.*$", f"port = {server.port}", text))
    return server.cfg.state_dir


@pytest.fixture
def tls_server(server):
    return server.url, server.cfg


class FakeLlm:
    """Answers like a model would; records what it was asked."""

    name = "fake"
    context_tokens = 4096

    def __init__(
        self, answer=None, error=False, reply=None, answers=True, follow=None, *, asked=None, tells=None, done=0
    ):
        self.answer = answer or {}  # to parsing
        self.reply = reply  # to answering a question from notes; None: an unusable reply
        self.answers = answers  # whether what was said answers the interview's question
        self.follow = follow  # to whether a question follows on from the one before, and what it asks in full
        self.kind = asked  # to what kind of answer a question wants
        self.tells = tells or (lambda _note: False)  # to whether a note tells of what is counted
        self.done = done  # to which open task (by number) something said was the doing of
        self.error = error
        self.asked: list[str] = []
        self.told: list[str] = []  # its instructions, call by call
        self.offered: list[str] = []  # the intents the model was last offered to choose from
        self.temperatures: list[float] = []  # how freely it was asked to answer, call by call

    def complete_json(self, system, user, schema, temperature=0.0):  # noqa: PLR0911 - one reply per schema
        self.asked.append(user)
        self.told.append(system)
        self.temperatures.append(temperature)
        self.offered = schema.get("properties", {}).get("intent", {}).get("enum", self.offered)
        if self.error:
            raise LlmError("model not running")
        if "found" in schema.get("properties", {}):
            return _within(schema, self.reply) if self.reply else {}
        if "follows" in schema.get("properties", {}):
            return self.follow or {"follows": False, "question": ""}
        if "asks" in schema.get("properties", {}):
            return self.kind or {"asks": "other", "event": "", "when": None}
        if "counts" in schema.get("properties", {}):
            return {"about": "what it tells", "counts": self.tells(user)}
        if "done" in schema.get("properties", {}):
            return {"done": self.done}
        if "answers" in schema.get("properties", {}):
            return {**self.answer, "answers": self.answers}
        return self.answer


def _within(schema, reply):
    """What a model server that enforces the schema would send: strings and lists cut at their limits."""
    out = dict(reply)
    for key, rule in schema["properties"].items():
        if isinstance(out.get(key), str) and "maxLength" in rule:
            out[key] = out[key][: rule["maxLength"]]
        if isinstance(out.get(key), list) and "maxItems" in rule:
            out[key] = out[key][: rule["maxItems"]]
    return out


# Words that mean the same thing share a dimension, so the fake finds "film" when asked about a "movie".
_SAME = {
    "film": "movie", "films": "movie", "movies": "movie", "watched": "movie", "watch": "movie", "cinema": "movie",
    "insomnia": "sleep", "sleeping": "sleep", "asleep": "sleep", "slept": "sleep",
    "pup": "dog", "puppy": "dog", "greyhound": "dog", "dogs": "dog",
}  # fmt: skip
_IGNORE = {"a", "an", "the", "i", "my", "me", "with", "what", "did", "do", "of", "to", "and", "about", "how", "was"}


class FakeEmbedder:
    """A stand-in embedding model: bag of words over a hashed vocabulary, with a few synonyms."""

    def __init__(self, name="fake-embed", error=False):
        self.name = name
        self.error = error
        self.calls = 0

    def embed(self, texts, *, query=False):
        import hashlib
        import re

        from mymind.nlu.embed import EmbedError

        self.calls += 1
        if self.error:
            raise EmbedError("embedding server not running")
        out = []
        for text in texts:
            v = [0.0] * 256
            for w in re.findall(r"[a-z]+", text.lower()):
                if w not in _IGNORE:
                    v[int(hashlib.md5(_SAME.get(w, w).encode(), usedforsecurity=False).hexdigest(), 16) % 256] += 1.0
            out.append(v)
        return out


class Remembers:
    """Starting at login: remembers each job installed, and how many times it was started."""

    def __init__(self):
        self.jobs = {}
        self.starts = {}

    def install(self, j):
        self.jobs[j.name] = j
        self.starts[j.name] = self.starts.get(j.name, 0) + 1
        return Status(True, f"start/{j.name}")

    def uninstall(self, j):
        self.jobs.pop(j.name, None)
        return Status(False, f"start/{j.name}")

    def status(self, j):
        return Status(j.name in self.jobs, f"start/{j.name}", current=self.jobs.get(j.name) == j)


class Launchd:
    """launchctl as far as MyMind uses it: what's loaded, in which domain, from which plist; and, through sudo, the
    files an administrator installs (with their owner)."""

    def __init__(self, gui_session=True, slow_bootout=0):
        self.loaded: dict[str, dict] = {}
        self.domains: dict[str, str] = {}
        self.owners: dict[str, str] = {}
        self.gui_session = gui_session  # someone is logged in at the screen
        self.slow_bootout = slow_bootout  # bootout returns at once; the job takes this many looks to go
        self.stopping: dict[str, int] = {}  # label: looks left until it's gone

    def __call__(self, argv):
        match list(argv):
            case ["sudo", *command]:
                return self.as_root(command)
            case ["launchctl", "bootstrap", domain, plist]:
                if domain.startswith("gui/") and not self.gui_session:
                    return 125  # "Domain does not support specified action"
                return self._load(domain, plist)
            case ["launchctl", "bootout", target]:
                return self._unload(target)
            case ["launchctl", "print", target]:
                return self._look(target)
        return 0

    def as_root(self, command):
        match command:
            case ["install", "-m", "644", "-o", owner, "-g", group, source, dest]:
                Path(dest).write_bytes(Path(source).read_bytes())
                self.owners[dest] = f"{owner}:{group}"
            case ["rm", "-f", path]:
                Path(path).unlink(missing_ok=True)
            case ["launchctl", "bootstrap", "system", plist]:
                if self.owners.get(plist) != "root:wheel":
                    return 5  # launchd won't load a system daemon anyone else could have changed
                return self._load("system", plist)
            case ["launchctl", "bootout", target]:
                return self._unload(target)
            case ["launchctl", "print", target]:
                return self._look(target)
        return 0

    def _look(self, target):
        label = target.split("/")[-1]
        if self.stopping.get(label):
            self.stopping[label] -= 1
            return 0
        return 0 if label in self.loaded else 113  # 113: "Could not find service"

    def _load(self, domain, plist):
        spec = plistlib.loads(Path(plist).read_bytes())
        if spec["Label"] in self.loaded or self.stopping.get(spec["Label"]):
            return 5  # launchd refuses to load a label twice, or while the last one is still going
        self.loaded[spec["Label"]] = spec
        self.domains[spec["Label"]] = domain
        return 0

    def _unload(self, target):
        label = target.split("/")[-1]
        self.domains.pop(label, None)
        if self.loaded.pop(label, None) is None:
            return 3
        if self.slow_bootout:
            self.stopping[label] = self.slow_bootout
        return 0


class Console:
    """Answers questions in order; an answer of "" (or none left) takes the default."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.lines = []

    def ask(self, question, default):
        self.lines.append(question)
        return self.answers.pop(0) or default if self.answers else default

    def say(self, text):
        self.lines.append(text)

    @property
    def text(self):
        return "\n".join(self.lines)


class Shortcut:
    """A launcher: whether it's there, and what it starts."""

    def __init__(self):
        self.job = None

    def install(self, job):
        self.job = job
        return Path("MyMind.app")

    def uninstall(self):
        self.job = None
        return Path("MyMind.app")

    def installed(self):
        return self.job is not None


class Tray(Remembers):
    """Push-to-talk's start at login and the tray it runs: starting it runs it, if it can start."""

    def __init__(self, running=False, can_start=True, shortcut_problem=""):
        super().__init__()
        self.is_running = running
        self.can_start = can_start
        self.quits = 0  # times a running tray was asked to quit
        self.problem = shortcut_problem  # what the running tray says about its shortcut (macOS: no permission yet)

    def install(self, j):
        self.is_running = self.is_running or self.can_start
        return super().install(j)

    def running(self):
        return self.is_running

    def quit(self):
        self.quits += self.is_running
        self.is_running = False

    def shortcut_problem(self):
        return self.problem if self.is_running else ""


def push_to_talk(tray=None, launcher=None):
    """Push-to-talk on a pretend computer: its start at login (which runs the tray) and its launcher."""
    from mymind.client.here import PushToTalk

    tray = tray if tray is not None else Tray()
    return PushToTalk(tray, launcher or Shortcut(), tray, start_s=0)


class Placed:
    """An embedding model that puts each card, by its title, at a set similarity to every question."""

    name = "placed"

    def __init__(self, **similarity):
        self.similarity = similarity

    def embed(self, texts, *, query=False):
        def vector(text):
            sim = 1.0 if query else next((s for t, s in self.similarity.items() if text.startswith(t)), 0.0)
            return [sim, (1 - sim**2) ** 0.5]

        return [vector(t) for t in texts]
