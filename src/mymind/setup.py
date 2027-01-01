"""`mymind setup`: everything a new install needs, asked in plain words, leaving MyMind running. Safe to run again:
it keeps your settings and changes only what you choose differently.

It joins the server and the client on this computer, like `local.py`, which it builds on."""

from __future__ import annotations

import enum
import os
import textwrap
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol
from urllib.parse import urlparse

from .config import DEFAULT_VAULT, Config, SttConfig, importable, installed_stt
from .local import (
    LOCAL_WAIT_S,
    THIS_COMPUTER_ONLY,
    init_server,
    server_answers,
    server_installed,
    server_job,
    server_log,
)
from .net import ALL_INTERFACES, LOOPBACK, WILDCARDS, network_name
from .ollama import (
    OLLAMA_PORT,
    BootStart,
    ModelServer,
    OllamaStart,
    OpenAICompatModels,
    has_model,
    name_to_use,
    ollama_here,
)
from .speech.extras import STT_PACKAGES, install_command, suggested_stt

if TYPE_CHECKING:
    from .autostart import Autostart
    from .client.here import PushToTalk
    from .client.pairing import Paired


class Use(enum.Enum):
    HERE = "1"
    SHARED = "2"
    SERVER = "3"
    CLIENT = "4"


USES = {
    Use.HERE: "Just this computer",
    Use.SHARED: "This computer, and other devices on my home network",
    Use.SERVER: "Only as the server for other devices (no push-to-talk here)",
    Use.CLIENT: "Only to talk to a MyMind server on another computer",
}

GET_OLLAMA = "https://ollama.com/download"
WIDTH = 100  # long lines wrap in the terminal
OLLAMA_WAIT_S = 30  # for an Ollama just started to answer
HERE = {"localhost", *LOOPBACK}  # a model server on this computer


class Console(Protocol):
    def ask(self, question: str, default: str) -> str: ...
    def say(self, text: str) -> None: ...


class Terminal:
    """Asks in the terminal; Enter (or no terminal to answer from) takes the default."""

    def ask(self, question: str, default: str) -> str:
        try:
            return input(f"{question} [{default}] ").strip() or default
        except EOFError:
            print()
            return default

    def say(self, text: str) -> None:
        for line in text.split("\n"):
            indent = " " * (len(line) - len(line.lstrip()))
            print(textwrap.fill(line, WIDTH, subsequent_indent=indent + "  ") if line else "")


class Defaults(Terminal):
    """`--yes`: every default, shown as it is taken."""

    def ask(self, question: str, default: str) -> str:
        print(f"{question} [{default}] {default}")
        return default


def _paired() -> bool:
    from .client.cli import paired_server
    from .client.config import ClientConfig

    return paired_server(ClientConfig.load(), quiet=True) is not None


def _pair_here(state: Path) -> Paired | None:
    from .client.config import ClientConfig
    from .local import pair_on_this_machine

    return pair_on_this_machine(ClientConfig.load(), state, wait_s=10)  # it has answered already


@dataclass
class Parts:
    """What setup works with; each can be replaced, to run it without the real system."""

    console: Console = field(default_factory=Terminal)
    server_autostart: Callable[[bool], Autostart] | None = None  # at boot, or at login; None: this system's own
    models: Callable[[str], ModelServer] = OpenAICompatModels  # by base URL
    installed: Callable[[str], bool] = importable  # by module name
    can_run_server: Callable[[], bool] = server_installed
    pair_here: Callable[[Path], Paired | None] = _pair_here
    paired: Callable[[], bool] = _paired  # push-to-talk here is paired already
    server_answers: Callable[[Config, float], bool] = server_answers  # waiting so many seconds for it to start
    remote: Callable[[], bool] = lambda: "SSH_CONNECTION" in os.environ  # run from another computer, over SSH
    ollama: Callable[[Path], OllamaStart | None] = ollama_here  # None: not here, or nothing to set up
    push_to_talk: PushToTalk | None = None  # on this computer; None: this system's own


def yes(answer: str) -> bool:
    """An answer to a yes/no question that means yes."""
    return answer.strip().lower() in ("y", "yes")


class Setup:
    def __init__(self, parts: Parts | None = None):
        self.parts = parts or Parts()
        self.say = self.parts.console.say
        self.ask = self.parts.console.ask
        self.answering = False  # the server set up here
        self.started = False  # set to start, now and later
        self.ollama_explained = False  # why Ollama isn't answering has been said
        self.reconfigured = False  # settings changed: a running server must restart to read them

    def run(self, state: Path, vault: Path | None = None) -> int:
        self.say("Setting up MyMind.\n")
        if self.parts.can_run_server():
            use = self._use(state)
        else:
            use = Use.CLIENT
            self.say("This copy of MyMind has only the client: it talks to a MyMind server on another computer.")
        cfg = None if use is Use.CLIENT else self._server(state, use, vault)
        if cfg is not None and not self.started:
            return 1
        if use is Use.SERVER:
            self._no_client()
        else:
            self._client(state, use)
        self._summary(cfg, use)
        return 0

    # ------------------------------------------------------------------ how it will be used
    def _use(self, state: Path) -> Use:
        default = Use.HERE
        if self.parts.remote():
            default = Use.SERVER
            self.say("You're connected over SSH, so there may be no one at this computer's screen for push-to-talk.")
        elif (state / "config.toml").exists() and Config.load(state).host not in LOOPBACK:
            default = Use.SHARED
        elif not (state / "config.toml").exists() and self.parts.paired():  # with a server on another computer
            default = Use.CLIENT
        self.say("How will you use MyMind on this computer?")
        for use, text in USES.items():
            self.say(f"  {use.value}) {text}")
        while True:
            answer = self.ask("Choose 1-4", default.value)
            try:
                return Use(answer)
            except ValueError:
                self.say("Please type 1, 2, 3 or 4.")

    # ------------------------------------------------------------------ the server
    def _server(self, state: Path, use: Use, vault: Path | None) -> Config:
        host = THIS_COMPUTER_ONLY if use is Use.HERE else ALL_INTERFACES
        path = state / "config.toml"
        changed = not path.exists()
        if path.exists():
            cfg = Config.load(state)
            self.say(f"\nKeeping your settings: {path}")
            if cfg.host != host and cfg.host in LOOPBACK | WILDCARDS:  # an address of your own choosing is kept
                cfg.save({"host": host})
                changed = True
                self.say("Other devices can now connect." if use is not Use.HERE else "Only this computer can connect.")
            self._speech(cfg)
        else:
            where = vault or Path(self.ask("\nWhere should your notes be kept?", DEFAULT_VAULT)).expanduser()
            stt = installed_stt(self.parts.installed)
            Config(state, where, host=host, stt=SttConfig(backend=stt) if stt else SttConfig()).write_default()
        cfg = Config.load(state)
        init_server(cfg)
        if installed_stt(self.parts.installed) is None:
            self.say(
                "\nNo speech-to-text package is installed, so MyMind can't hear you yet (typing works). "
                f"Add one with: {install_command(suggested_stt())}"
            )
        at_boot = use is Use.SERVER or self.parts.remote()  # with no one logged in
        if at_boot:
            cfg = self._ollama_at_boot(cfg)  # first: the models are checked on it
        self._models(cfg)
        when = "when this computer starts" if at_boot else "when you log in"
        self.started = self._start_server(cfg, at_boot, changed or self.reconfigured)
        if not self.started:
            return cfg
        self.say("\nWaiting for the server to start (the first time can take a minute)…")
        self.answering = self.parts.server_answers(cfg, LOCAL_WAIT_S)
        if self.answering:
            self.say(f"The server is running, and starts {when}.")
        else:
            self.say(
                f"The server hasn't answered yet. It starts {when}; its log says why it isn't running: "
                f"{server_log(state)}"
            )
        return cfg

    def _start_server(self, cfg: Config, at_boot: bool, changed: bool) -> bool:
        """Set the server to start at boot or at login (not both: the second would find its port taken), and start
        it now. One that runs as it's set up is left alone, unless a setting it reads at start `changed`."""
        from .autostart import AutostartError

        job = server_job(cfg.state_dir)
        starts, other = self._server_starts(at_boot), self._server_starts(not at_boot)
        try:
            if other.status(job).installed:  # (on Linux it's the same unit: set up again just below)
                other.uninstall(job)
            stale = changed or not starts.status(job).current  # (another copy of MyMind, say)
            if stale or not self.parts.server_answers(cfg, 0):
                if at_boot:
                    self.say("\nStarting the server with no one logged in needs an administrator's password, once.")
                starts.install(job)
        except AutostartError as e:
            self.say(f"\nThe server isn't set to start: {e}.")
            return False
        return True

    def _server_starts(self, at_boot: bool) -> Autostart:
        if self.parts.server_autostart is not None:
            return self.parts.server_autostart(at_boot)
        from .autostart import for_this_system

        return for_this_system(at_boot=at_boot)

    def _ollama_at_boot(self, cfg: Config) -> Config:
        """A server that starts at boot needs its models then too: Ollama, if it's the model server here. Returns
        the settings, pointed at a boot-time Ollama on another port if you say so."""
        url = urlparse(cfg.llm.base_url)
        ollama = self.parts.ollama(cfg.state_dir) if cfg.llm.backend == "openai" and url.hostname in HERE else None
        if ollama is None:
            return cfg
        boot = ollama.at_boot()
        port = url.port or OLLAMA_PORT
        if boot is not None and boot.port != port:
            cfg = self._use_ollama_on(boot, cfg)
        elif boot is not None:
            self.say(f"\nOllama starts when this computer starts, too ({boot.where}).")
            if self.parts.models(cfg.llm.base_url).models() is None:
                self.say(f"It isn't answering on port {port} now, though: its log should say why.")
                self.ollama_explained = True
        else:
            self._start_ollama_at_boot(ollama, cfg)
        if login := ollama.at_login():
            self.say(f"{login}: only one Ollama can run, so turn that off.")
        return cfg

    def _use_ollama_on(self, boot: BootStart, cfg: Config) -> Config:
        """A boot-time Ollama on another port: use it rather than start a second one (each holds its own models)."""
        there = f"http://localhost:{boot.port}/v1"
        question = f"\n{boot.where} starts Ollama at boot, on port {boot.port}. Use it for MyMind? (y/n)"
        if not yes(self.ask(question, "y")):
            self.say(f"MyMind stays with {cfg.llm.base_url}; to use that Ollama later, set base_url to {there}")
            self.say("under [llm] and [embedding] in the config (or on the web page's settings).")
            return cfg
        changes = {"llm": {"base_url": there}}
        if urlparse(cfg.embedding.base_url).hostname in HERE:
            changes["embedding"] = {"base_url": there}
        cfg.save(changes)
        self.reconfigured = True
        self.say(f"MyMind now uses the Ollama at {there}.")
        return Config.load(cfg.state_dir)

    def _start_ollama_at_boot(self, ollama: OllamaStart, cfg: Config) -> None:
        from .autostart import AutostartError

        server = self.parts.models(cfg.llm.base_url)
        running = server.models() is not None
        self.say("\nStarting Ollama with no one logged in needs an administrator's password, once.")
        try:
            ollama.set_at_boot(start_now=not running)
        except AutostartError as e:
            self.say(f"Ollama isn't set to start when this computer starts: {e}.")
            return
        if running:
            self.say(
                "Ollama now starts when this computer starts; it takes over from the one running now at the "
                "next restart."
            )
            return
        self.say("Ollama now starts when this computer starts, and is starting now…")
        deadline = time.monotonic() + OLLAMA_WAIT_S
        while server.models() is None and time.monotonic() < deadline:
            time.sleep(1)

    def _speech(self, cfg: Config) -> None:
        """A configured speech package that's gone is replaced by one that's there."""
        needs = STT_PACKAGES.get(cfg.stt.backend)
        have = installed_stt(self.parts.installed)
        if needs is None or self.parts.installed(needs[0]) or have is None:
            return
        question = f"Speech is set to {cfg.stt.backend}, which isn't installed. Use {have} instead? (y/n)"
        if yes(self.ask(question, "y")):
            cfg.save({"stt": {"backend": have}})
            self.reconfigured = True

    def _models(self, cfg: Config) -> None:
        wanted: dict[str, dict[str, str]] = {}  # by server, then by section of the config
        for key, section in (("llm", cfg.llm), ("embedding", cfg.embedding)):
            if section.backend == "openai":
                wanted.setdefault(section.base_url, {})[key] = section.model
        for url, models in wanted.items():
            server = self.parts.models(url)
            have = server.models()
            if have is None:
                self._no_model_server(url, server.can_pull())
                continue
            names = list((self._names_ollama_knows(cfg, models, have) if server.can_pull() else models).values())
            missing = [n for n in names if not has_model(have, n)]
            if not missing:
                self.say(f"\nModels ready: {', '.join(names)}")
            elif not server.can_pull():
                self.say(f"\nThe model server at {url} doesn't have {', '.join(missing)}: add them there.")
            elif yes(self.ask(f"\nDownload {', '.join(missing)}? 4 to 10 GB, once. (y/n)", "y")):
                for name in missing:
                    self.say(f"Downloading {name}…")
                    if not server.pull(name):
                        self.say(f"Couldn't download {name}. Try later with: ollama pull {name}")
            else:
                self.say("Skipped. Until they're there, MyMind understands you by rules and searches by keywords.")
                self.say("Download them later with: " + "; ".join(f"ollama pull {n}" for n in missing))

    def _names_ollama_knows(self, cfg: Config, by_section: dict[str, str], have: set[str]) -> dict[str, str]:
        """A Hugging Face model can be in the config by its path alone; Ollama needs its whole name."""
        names = {key: name_to_use(typed, have) for key, typed in by_section.items()}
        changes = {key: {"model": name} for key, name in names.items() if name != by_section[key]}
        if changes:
            cfg.save(changes)
            self.reconfigured = True
        return names

    def _no_model_server(self, url: str, ollama_here: bool) -> None:
        if self.ollama_explained:
            return
        if ollama_here:
            self.say(f"\nOllama is installed but not running ({url}): start it, then run `mymind setup` again.")
            return
        self.say(
            f"\nNo model server is running at {url}. MyMind works without one: it understands you by rules and "
            f"searches by keywords. For answers in its own words and search by meaning, get Ollama from "
            f"{GET_OLLAMA}, start it, then run `mymind setup` again."
        )

    # ------------------------------------------------------------------ push-to-talk
    def _client(self, state: Path, use: Use) -> None:
        from .autostart import AutostartError

        if self.parts.paired():
            self.say("\nPush-to-talk is paired already.")
        elif use is Use.CLIENT:
            self.say("\nWhen push-to-talk starts, its pairing page opens in your browser: choose your server there.")
        elif self.answering and self.parts.pair_here(state):
            self.say("\nPush-to-talk on this computer is paired with its server.")
        else:
            self.say("\nCouldn't pair yet: when push-to-talk starts, its pairing page offers Just this computer.")
        push_to_talk = self._push_to_talk()
        if push_to_talk.set_up():
            self.say("Push-to-talk starts when you log in, and is running now: look for the MyMind icon in the tray.")
            if problem := push_to_talk.shortcut_problem():
                self.say(problem)
        else:
            log = push_to_talk.job.log
            self.say(f"Push-to-talk starts when you log in, but it didn't start now: its log may say why, {log}.")
        try:
            where = push_to_talk.add_launcher()
        except AutostartError as e:
            self.say(f"No launcher was made: {e}.")
        else:
            self.say(f"To start it again after quitting it, open MyMind with your other apps ({where}).")

    def _no_client(self) -> None:
        removed = self._push_to_talk().remove()
        if removed:
            self.say("\n" + "\n".join(removed))

    def _push_to_talk(self) -> PushToTalk:
        if self.parts.push_to_talk is None:
            from .client.here import PushToTalk

            self.parts.push_to_talk = PushToTalk.here()
        return self.parts.push_to_talk

    # ------------------------------------------------------------------ what to do next
    def _summary(self, cfg: Config | None, use: Use) -> None:
        from .certs import fingerprint

        self.say("\nMyMind is set up.")
        if cfg is not None:
            self.say(f"  notes:       {cfg.vault}")
            if use is Use.HERE:
                self.say(f"  web page:    https://localhost:{cfg.port}  (sign in with a code from `mymind pair`)")
            else:
                also = "".join(f" or https://{ip}:{cfg.port}" for ip in _home_addresses()[:2])
                self.say(f"  web page:    https://{network_name()}.local:{cfg.port}{also}")
                self.say("               (sign in with a code from `mymind pair`)")
            self.say(f"  server log:  {server_log(cfg.state_dir)}")
            if use is not Use.HERE:
                self.say(f"  certificate: {fingerprint(cfg.cert_path.read_text(encoding='utf-8'))}")
                self.say(
                    "  other devices: install MyMind there and choose Look for servers on my network, or type this "
                    "computer's name and a code from `mymind pair`; check the certificate matches."
                )
        if use is not Use.SERVER:
            self.say(
                "If your system asks whether MyMind may use the microphone, or the keyboard for its shortcut, allow it."
            )


def _home_addresses() -> list[str]:
    """This computer's addresses on the home network (private ones first; they can change)."""
    try:
        from .discovery import own_addresses

        found = own_addresses()
    except ImportError:  # pragma: no cover - comes with the server
        return []
    private = ("192.168.", "10.", *(f"172.{n}." for n in range(16, 32)))
    return sorted(found, key=lambda ip: not ip.startswith(private))
