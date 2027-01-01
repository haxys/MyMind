"""The model server on this computer: which models it has, downloading more, and whether Ollama starts at boot.

A server that starts at boot is only as useful as its models: if Ollama starts only when someone logs in, a headless
server answers by rules alone after a restart. Each system's tools are injected so the logic is testable anywhere."""

from __future__ import annotations

import getpass
import json
import platform
import plistlib
import re
import shutil
import subprocess
from collections.abc import Callable, Generator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .autostart import AutostartError, Job, LaunchDaemon, Run

HUGGING_FACE = "hf.co"  # where Ollama also downloads from: hf.co/<owner>/<repository>[:<version>]
_HF_ADDRESS = re.compile(r"(?:https?://)?(?:www\.)?(?:huggingface\.co|hf\.co)/", re.IGNORECASE)
_HF_PATH = re.compile(r"\w[\w.-]*/\w[\w.-]*(:[\w.-]+)?")
_HF_FILE = re.compile(r"([^/]+/[^/]+)/(?:blob|resolve)/[^/]+/(?:.+/)?([^/]+\.gguf)", re.IGNORECASE)


def hugging_face_name(typed: str) -> str | None:
    """Ollama's name for a Hugging Face model given as its path ("owner/model-GGUF", with ":Q8_0" for one version),
    its web address, or the "ollama run …" line its page shows. None if it isn't one."""
    text = re.sub(r"^ollama\s+(run|pull)\s+", "", typed.strip())
    path = re.split(r"[?#]", _HF_ADDRESS.sub("", text, count=1))[0].rstrip("/")
    if path != text:  # an address, which can be of a page within the repository
        path = re.sub(r"/tree/.*", "", _HF_FILE.sub(r"\1:\2", path))
    return f"{HUGGING_FACE}/{path}" if _HF_PATH.fullmatch(path) else None


def has_model(models: set[str], name: str) -> bool:
    return name in models or (":" not in name and f"{name}:latest" in models)


def name_to_use(typed: str, have: set[str]) -> str:
    """The name to ask Ollama for. One it has already comes first: its own library has "owner/model" names too."""
    return typed if has_model(have, typed) else hugging_face_name(typed) or typed


class DownloadError(Exception):
    """Ollama couldn't download a model; says why."""


def _why_not(name: str, error: str) -> str:
    """Ollama's reason for not downloading a model, in words that say what to do about it."""
    if "sharded" in error:
        return f"{name} is split over several files, which Ollama can't download. Choose a smaller version or model."
    if "not GGUF" in error:
        return f"{name} isn't in the GGUF format Ollama needs. Look on Hugging Face for a copy with GGUF in its name."
    if "valid quantization" in error:
        return f"{name}: there's no such version. Leave out the part after the colon for the usual one."
    if name.startswith(f"{HUGGING_FACE}/") and re.search(
        r"\b401\b|unauthorized|realm host|restricted|does not exist", error, re.IGNORECASE
    ):
        return (
            f"{name} isn't on Hugging Face, or is private or needs its terms accepted. Check the spelling, or look "
            "for a copy with GGUF in its name."
        )
    if "does not exist" in error:
        return f"Ollama has no model called {name}. For one on Hugging Face, give its owner too: owner/model."
    return f"Ollama couldn't download {name}: {error}"


class ModelServer(Protocol):
    def models(self) -> set[str] | None:
        """The models it has; None if it isn't answering."""

    def can_pull(self) -> bool:
        """Whether it can be asked to download more (Ollama's command is here)."""

    def pull(self, name: str) -> bool: ...


class OpenAICompatModels:
    """An OpenAI-compatible model server (Ollama, LM Studio, llama.cpp): what it has, and Ollama's own command to
    download more."""

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self.ollama_url = self.base_url.removesuffix("/v1")  # Ollama's own API, beside the OpenAI-compatible one

    def models(self) -> set[str] | None:
        import httpx

        try:
            r = httpx.get(f"{self.base_url}/models", timeout=5)
            r.raise_for_status()
            return {m["id"] for m in r.json()["data"]}
        except (httpx.HTTPError, KeyError, TypeError, ValueError):
            return None

    def can_pull(self) -> bool:
        return shutil.which("ollama") is not None

    def pull(self, name: str) -> bool:
        ollama = shutil.which("ollama")  # it shows its own progress
        return ollama is not None and subprocess.run([ollama, "pull", name], check=False).returncode == 0  # noqa: S603 - a fixed program and a model name, no shell

    def is_ollama(self) -> bool:
        """Whether it has Ollama's own API, on this computer or another: then `download` works."""
        return self._ollama("version") is not None

    def download(self, name: str, progress: Callable[[int, int], None], cancelled: Callable[[], bool]) -> bool:
        """Have Ollama download a model, telling `progress` the bytes done and in all. False if `cancelled`; what's
        done by then is kept, and the next try goes on from there. Raises DownloadError."""
        import httpx

        layers: dict[str, tuple[int, int]] = {}
        try:
            with closing(self._pulling(name)) as updates:
                for update in updates:
                    if cancelled():
                        return False
                    if error := update.get("error"):
                        raise DownloadError(_why_not(name, str(error)))
                    if update.get("status") == "success":
                        return True
                    if total := update.get("total"):
                        layers[update["digest"]] = (update.get("completed", 0), total)
                        progress(sum(done for done, _ in layers.values()), sum(size for _, size in layers.values()))
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as e:
            raise DownloadError(f"The download of {name} broke off ({e}). Try again: it goes on from there.") from e
        raise DownloadError(f"The download of {name} broke off. Try again: it goes on from there.")

    def _pulling(self, name: str) -> Generator[dict[str, Any]]:
        import httpx

        quiet_s = 600  # checking a large file, Ollama says nothing until it's done
        timeout = httpx.Timeout(10, read=quiet_s)
        with httpx.stream("POST", f"{self.ollama_url}/api/pull", json={"model": name}, timeout=timeout) as r:
            for line in r.iter_lines():
                if line:
                    yield json.loads(line)

    def memory_used(self, name: str) -> int | None:
        """The bytes a model takes in memory now; None if it isn't loaded, or that can't be told."""
        try:
            for m in (self._ollama("ps") or {}).get("models", []):
                if has_model({m["name"]}, name):
                    return int(m["size"])
        except (KeyError, TypeError, ValueError):
            return None
        return None

    def _ollama(self, what: str) -> dict[str, Any] | None:
        import httpx

        try:
            r = httpx.get(f"{self.ollama_url}/api/{what}", timeout=5)
            r.raise_for_status()
            data = r.json()
        except (httpx.HTTPError, ValueError):
            return None
        return data if isinstance(data, dict) else None


OLLAMA_PORT = 11434  # Ollama's own default
OUR_OLLAMA = "mymind-ollama"  # the start at boot setup gives Ollama, when it had none


@dataclass(frozen=True)
class BootStart:
    """What starts Ollama when the computer does, and the port that Ollama listens on."""

    where: str
    port: int


class OllamaStart(Protocol):
    """How Ollama starts on this computer."""

    def at_boot(self) -> BootStart | None:
        """What starts it when the computer does, with no one logged in; None if nothing does."""

    def at_login(self) -> str | None:
        """What starts it when you log in, and how to turn that off; None if nothing does."""

    def set_at_boot(self, start_now: bool) -> None:
        """Start it at boot (and now, unless one is running already). Raises AutostartError if it can't."""


def _ollama_spec(plist: Path) -> dict[str, object] | None:
    """The launchd job in `plist`, if it runs Ollama."""
    try:
        spec = plistlib.loads(plist.read_bytes())
    except (OSError, plistlib.InvalidFileException, ValueError):
        return None
    argv = spec.get("ProgramArguments") or [spec.get("Program", "")]
    return spec if argv and Path(str(argv[0])).name == "ollama" else None


def ollama_port(host: str) -> int:
    """The port in an OLLAMA_HOST setting ("0.0.0.0:13579", "http://localhost:9000", "127.0.0.1")."""
    after = host.split("://", 1)[-1].rsplit("]", 1)[-1]  # (an IPv6 address has colons of its own)
    port = after.rsplit(":", 1)[1] if ":" in after else ""
    return int(port) if port.isdigit() else OLLAMA_PORT


class OllamaOnMac:
    """Ollama as a LaunchDaemon that runs as you, so it uses the models in your ~/.ollama."""

    def __init__(  # noqa: PLR0913 - where things are, injectable for tests
        self,
        ollama: str,
        user: str,
        home: Path,
        state_dir: Path,
        run: Run,
        *,
        daemons: Path = Path("/Library/LaunchDaemons"),
    ):
        self.ollama = ollama
        self.user = user
        self.home = home
        self.log = state_dir / "logs" / "ollama.log"
        self.daemons = daemons
        self.agents = home / "Library" / "LaunchAgents"
        self.launchd = LaunchDaemon(user, home, run, daemons)

    def at_boot(self) -> BootStart | None:
        for plist in sorted(self.daemons.glob("*.plist")):
            spec = _ollama_spec(plist)
            if spec is not None:
                env = spec.get("EnvironmentVariables")
                host = env.get("OLLAMA_HOST", "") if isinstance(env, dict) else ""
                return BootStart(str(plist), ollama_port(str(host)))
        return None

    def at_login(self) -> str | None:
        for plist in sorted(self.agents.glob("*.plist")):
            if _ollama_spec(plist) is None:
                continue
            if plist.name.startswith(("homebrew.", "sh.brew.")):
                return "Homebrew also starts Ollama when you log in (turn that off with: brew services stop ollama)"
            return f"{plist} also starts Ollama when you log in"
        return None

    def set_at_boot(self, start_now: bool) -> None:
        self.launchd.install(Job(OUR_OLLAMA, [self.ollama, "serve"], self.log), start_now=start_now)


class OllamaOnLinux:
    """Ollama's own Linux installer sets it to start at boot (a system service); this only checks that."""

    def __init__(self, run: Run):
        self.run = run

    def at_boot(self) -> BootStart | None:
        enabled = self.run(["systemctl", "is-enabled", "ollama"]) == 0
        return BootStart("ollama.service", OLLAMA_PORT) if enabled else None

    def at_login(self) -> str | None:
        return None

    def set_at_boot(self, start_now: bool) -> None:
        raise AutostartError("Ollama's installer sets that up; to do it now: sudo systemctl enable --now ollama")


def ollama_here(state_dir: Path) -> OllamaStart | None:  # pragma: no cover - the real system
    """How Ollama starts on this computer; None if it isn't installed, or on Windows (no start at boot there yet)."""
    from .autostart import _run

    ollama = shutil.which("ollama")
    if ollama is None:
        return None
    system = platform.system()  # (not sys.platform, which type-checks only this system's branch)
    if system == "Darwin":
        return OllamaOnMac(ollama, getpass.getuser(), Path.home(), state_dir, _run)
    if system == "Linux":
        return OllamaOnLinux(_run)
    return None
