"""The model server on this computer: which models it has, downloading more, and whether Ollama starts at boot.

A server that starts at boot is only as useful as its models: if Ollama starts only when someone logs in, a headless
server answers by rules alone after a restart. Each system's tools are injected so the logic is testable anywhere."""

from __future__ import annotations

import getpass
import platform
import plistlib
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .autostart import AutostartError, Job, LaunchDaemon, Run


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
