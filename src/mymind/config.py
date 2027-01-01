"""Server configuration: <state dir>/config.toml, loaded into typed sections."""

from __future__ import annotations

import importlib.util
import logging
import os
import platform
import sys
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Self

from .core.files import write_whole
from .net import ALL_INTERFACES, DEFAULT_PORT

log = logging.getLogger(__name__)


def default_state() -> Path:
    """The server's state folder: $MYMIND_STATE, else ~/.mymind."""
    return Path(os.environ.get("MYMIND_STATE", "~/.mymind")).expanduser()


DEFAULT_STATE = default_state()
# Not ~/MyMind: on macOS's case-insensitive disk that is the same folder as a ~/mymind code checkout.
DEFAULT_VAULT = "~/MyMindVault"


class ConfigError(ValueError):
    pass


class _Section:
    @classmethod
    def from_dict(cls, data: dict[str, Any], section: str) -> Self:
        known = {f.name for f in fields(cls)}  # type: ignore[arg-type]  # cls is always a dataclass here
        unknown = set(data) - known
        if unknown:
            raise ConfigError(f"unknown setting(s) in [{section}]: {', '.join(sorted(unknown))}")
        return cls(**data)


def importable(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def installed_stt(installed: Callable[[str], bool] = importable) -> str | None:
    """The speech-to-text backend installed here (the first, in order of preference), if any."""
    from .speech.extras import STT_PACKAGES

    return next((name for name, (module, _) in STT_PACKAGES.items() if installed(module)), None)


@dataclass
class SttConfig(_Section):
    backend: str = field(
        default_factory=lambda: installed_stt() or ("whispercpp" if platform.system() == "Darwin" else "faster-whisper")
    )
    model: str = "small.en"
    language: str = "en"
    device: str = "auto"  # faster-whisper only
    compute_type: str = "default"  # faster-whisper only
    text: str = ""  # dummy backend only: fixed transcript for tests


@dataclass
class TtsConfig(_Section):
    backend: str = field(default_factory=lambda: "say" if platform.system() == "Darwin" else "piper")
    voice: str = ""
    voices: dict[str, str] = field(default_factory=dict)  # a voice per language ("de" = "Anna"); else `voice`


GEMMA, BONSAI = "gemma4:e4b", "bonsai-2:9b"
# Loaded, Gemma takes about 12 GB on Apple Silicon. A 16 GB computer that does little else can run it, but speech,
# search and other programs need room too. Bonsai's download is about 3 GB. See docs/testing.md, "Choosing a language
# model".
GEMMA_NEEDS_GB = 24


def memory_gb() -> float | None:
    """This computer's memory; None if it doesn't say."""
    try:
        if sys.platform == "win32":
            import ctypes

            kb = ctypes.c_ulonglong()
            known = ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kb))
            gb = kb.value / 2**20 if known else None
        else:
            gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (OSError, ValueError):
        return None
    return gb


def suggested_llm(memory: float | None) -> str:
    """The language model that suits a computer with this much memory (GB). Some is often kept back by the hardware, so
    a little less than is needed will do."""
    return GEMMA if memory is not None and memory >= GEMMA_NEEDS_GB - 1 else BONSAI


@dataclass
class LlmConfig(_Section):
    backend: str = "openai"  # openai (any OpenAI-compatible server: Ollama, LM Studio, llama.cpp) | none
    base_url: str = "http://localhost:11434/v1"  # Ollama's default
    model: str = field(default_factory=lambda: suggested_llm(memory_gb()))
    timeout_s: float = 30.0  # a model that has to load first can take well over 10 s
    # how much the model can read and write at once, as set on the model server (Ollama's default on a computer with
    # under 24 GB of video memory): the more, the more notes are read for a question
    context_tokens: int = 4096
    # how freely the model words what it says, answers and interview questions (0: the same words every time);
    # understanding what you say is always at 0
    answer_temperature: float = 0.5


@dataclass
class EmbedConfig(_Section):
    backend: str = "openai"  # openai (Ollama or any OpenAI-compatible server) | none (keyword search only)
    base_url: str = "http://localhost:11434/v1"
    model: str = "nomic-embed-text"  # changing it re-embeds every card
    # nomic-embed-text is trained with these prefixes; set both to "" for models that don't use them
    query_prefix: str = "search_query: "
    document_prefix: str = "search_document: "
    # a card found only by meaning must be at least this close; model-specific: `mymind eval --sweep` (docs/testing.md)
    min_similarity: float = 0.55
    timeout_s: float = 10.0


@dataclass
class AudioConfig(_Section):
    keep: bool = False  # hidden debugging opt-in: keep recordings as Opus in <vault>/audio


@dataclass
class HistoryConfig(_Section):
    enabled: bool = True
    commit_quiet_s: float = 30.0


@dataclass
class BackupConfig(_Section):
    dir: str = ""  # a folder on another drive or a NAS; MyMind mirrors the vault's history there daily
    warn_after_days: float = 7.0


@dataclass
class DiscoveryConfig(_Section):
    announce: bool = True  # say where this server is on the home network (not when host is 127.0.0.1)


@dataclass
class WatchConfig(_Section):
    quiet_s: float = 2.0


@dataclass
class InterviewConfig(_Section):
    wait_s: float = 120.0  # "ask me something": with no reply for this long, the interview ends quietly


def tls_files(state_dir: Path) -> tuple[Path, Path]:
    """Where a server keeps its certificate and private key."""
    tls = Path(state_dir) / "tls"
    return tls / "cert.pem", tls / "key.pem"


DEFAULT_TOML = """\
# MyMind server configuration
vault  = "{vault}"
host   = "{host}"      # listen on the home network; use "127.0.0.1" for this machine only
port   = {port}

[stt]
backend = "{stt}"       # whispercpp | mlx | faster-whisper | dummy
model   = "small.en"    # whisper model size or path
language = "en"

[tts]
backend = "{tts}"       # say (macOS built-in, no download) | piper | dummy
voice   = ""            # say: e.g. "Samantha"; piper: path to a .onnx voice
# voices = {{ de = "Anna", fr = "Thomas" }}   # a voice for each other language a device speaks

[llm]
backend  = "openai"     # any OpenAI-compatible server (Ollama, LM Studio, llama.cpp) | none (rules only)
base_url = "http://localhost:11434/v1"
model    = "{llm}"   # chosen for this computer's memory; compare: `mymind bench-parser`, `mymind eval --answers`
context_tokens = 4096   # what the model server allows (Ollama: OLLAMA_CONTEXT_LENGTH); more reads more notes at once

[embedding]                # finds cards by meaning, not just by their words
backend  = "openai"     # any OpenAI-compatible server (Ollama) | none (keyword search only)
base_url = "http://localhost:11434/v1"
model    = "nomic-embed-text"   # changing it re-embeds every card
min_similarity = {min_similarity}   # set per model with `mymind eval --sweep`

[history]
enabled = true
commit_quiet_s = 30     # batch outside edits into one commit after this much quiet

[watch]
quiet_s = 2             # wait for this much quiet before reindexing an edited file

[discovery]
announce = true         # let clients find this server on the home network (never when host is 127.0.0.1)

[interview]
wait_s = 120            # "ask me something": with no reply for this long, the interview ends quietly

[backup]
dir = ""                # a folder on another drive or a NAS (it must exist); the vault is mirrored there daily
warn_after_days = 7     # say so when the last backup (MyMind's or Time Machine's) is older than this
"""


@dataclass
class Config:
    state_dir: Path
    vault: Path
    host: str = ALL_INTERFACES
    port: int = DEFAULT_PORT
    stt: SttConfig = field(default_factory=SttConfig)
    tts: TtsConfig = field(default_factory=TtsConfig)
    llm: LlmConfig = field(default_factory=LlmConfig)
    embedding: EmbedConfig = field(default_factory=EmbedConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    history: HistoryConfig = field(default_factory=HistoryConfig)
    watch: WatchConfig = field(default_factory=WatchConfig)
    backup: BackupConfig = field(default_factory=BackupConfig)
    discovery: DiscoveryConfig = field(default_factory=DiscoveryConfig)
    interview: InterviewConfig = field(default_factory=InterviewConfig)

    @property
    def config_path(self) -> Path:
        return self.state_dir / "config.toml"

    @property
    def cert_path(self) -> Path:
        return tls_files(self.state_dir)[0]

    @classmethod
    def load(cls, state_dir: Path | None = None) -> Config:
        state_dir = Path(state_dir or DEFAULT_STATE).expanduser()
        path = state_dir / "config.toml"
        data: dict[str, Any] = tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        sections: dict[str, type[_Section]] = {
            "stt": SttConfig,
            "tts": TtsConfig,
            "llm": LlmConfig,
            "embedding": EmbedConfig,
            "audio": AudioConfig,
            "history": HistoryConfig,
            "watch": WatchConfig,
            "backup": BackupConfig,
            "discovery": DiscoveryConfig,
            "interview": InterviewConfig,
        }
        unknown = set(data) - {"vault", "host", "port", *sections}
        if unknown:
            raise ConfigError(f"unknown setting(s) in {path}: {', '.join(sorted(unknown))}")
        return cls(
            state_dir=state_dir,
            vault=Path(data.get("vault", DEFAULT_VAULT)).expanduser(),
            host=data.get("host", ALL_INTERFACES),
            port=int(data.get("port", DEFAULT_PORT)),
            **{name: kind.from_dict(data.get(name, {}), name) for name, kind in sections.items()},  # type: ignore[arg-type]  # mypy cannot match **kwargs to fields
        )

    def save(self, changes: dict[str, Any]) -> None:
        """Write changed settings into config.toml, keeping the rest and its comments: {section: {name: value}}, or
        {name: value} for one at the top (vault, host, port)."""
        import tomlkit  # only the settings page needs it

        self.write_default()
        doc = tomlkit.parse(self.config_path.read_text(encoding="utf-8"))
        for section, values in changes.items():
            if not isinstance(values, dict):
                doc[section] = values
                continue
            table = doc.setdefault(section, tomlkit.table())
            for name, value in values.items():
                table[name] = value
        write_whole(self.config_path, tomlkit.dumps(doc))

    def write_default(self) -> Path:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        if not self.config_path.exists():
            text = DEFAULT_TOML.format(
                port=DEFAULT_PORT,
                vault=self.vault.as_posix(),
                host=self.host,
                stt=self.stt.backend,
                tts=self.tts.backend,
                llm=self.llm.model,
                min_similarity=self.embedding.min_similarity,
            )
            self.config_path.write_text(text, encoding="utf-8")
        return self.config_path
