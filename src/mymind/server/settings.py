"""Settings changed while the server runs: each change is tried first, applied at once, then kept in config.toml."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..config import Config
from ..core.backup import Backup, BackupError
from ..core.embedding import EmbedError
from ..nlu.embed import check as check_embedder
from ..nlu.embed import make_embedder
from ..nlu.llm import LlmError, make_llm
from ..nlu.llm import check as check_llm
from ..ollama import OpenAICompatModels, has_model, name_to_use
from ..speech import stt as stt_backends
from ..speech import tts as tts_backends
from .download import ModelDownload

if TYPE_CHECKING:
    from .deps import Services

log = logging.getLogger(__name__)


class SettingsError(ValueError):
    """A change that was refused; nothing was changed."""


@dataclass(frozen=True)
class Setting:
    section: str
    name: str
    label: str
    help: str = ""
    choices: tuple[str, ...] = ()
    low: float | None = None
    high: float | None = None

    @property
    def key(self) -> str:
        return f"{self.section}.{self.name}"


def _backends(registry: dict[str, Any]) -> tuple[str, ...]:
    return tuple(name for name in registry if name != "dummy")  # dummy is for tests


MODEL_HELP = (
    "A name from Ollama (gemma4:e4b) or a Hugging Face path (owner/model-GGUF, with :Q8_0 for one version). One that "
    "isn't there is downloaded first. Compare models with mymind bench-parser."
)
EMBEDDING_HELP = (
    "From Ollama or Hugging Face, like the model above. Changing it embeds every note again. Not English? Try bge-m3."
)
WHISPER_HELP = (
    "A Whisper size (small.en, medium.en) or a path. Parakeet uses its own, whatever the size. A new one may download "
    "first."
)
SETTINGS = (
    Setting("stt", "backend", "Speech recognition", choices=_backends(stt_backends.BACKENDS)),
    Setting("stt", "model", "Speech model", WHISPER_HELP),
    Setting("stt", "language", "Language", "en, de, fr…: what MyMind hears. A paired device can have its own."),
    Setting("tts", "backend", "Voice engine", "say is built into macOS.", choices=_backends(tts_backends.BACKENDS)),
    Setting("tts", "voice", "Voice", "say: a voice name such as Samantha (blank: system voice). piper: a .onnx path."),
    Setting("llm", "backend", "Language model", "none: rules only.", choices=("openai", "none")),
    Setting("llm", "base_url", "Model server", "Any OpenAI-compatible server, such as Ollama."),
    Setting("llm", "model", "Model", MODEL_HELP),
    Setting("embedding", "backend", "Search by meaning", "none: keywords only.", choices=("openai", "none")),
    Setting("embedding", "base_url", "Embedding server"),
    Setting("embedding", "model", "Embedding model", EMBEDDING_HELP),
    Setting(
        "embedding",
        "min_similarity",
        "Closest match by meaning",
        "0 to 1. Higher refuses more; set it with mymind eval --sweep.",
        low=0.0,
        high=1.0,
    ),
    Setting(
        "backup",
        "dir",
        "Backup folder",
        "A folder on another drive or a NAS (it must exist). The vault's history is copied there daily. Blank: none.",
    ),
)
BY_KEY = {s.key: s for s in SETTINGS}
PART = {"stt": "stt", "tts": "tts", "llm": "llm", "embedding": "embeddings", "backup": "backup"}  # in Health
MODEL_SECTIONS = ("llm", "embedding")  # whose model is on a model server
LOAD_S = 120.0  # for a new model to load and answer, the first time
Changes = dict[str, dict[str, Any]]  # by section, then by name
Switch = Callable[[], None]


class LiveSettings:
    def __init__(self, services: Services):
        self.services = services
        self.cfg = services.cfg
        self._lock = threading.Lock()
        self._download: ModelDownload | None = None  # the last one, until the next change
        self._prepare: dict[str, Callable[[Any, set[str]], Switch]] = {
            "stt": self._prepare_stt,
            "tts": self._prepare_tts,
            "llm": self._prepare_llm,
            "embedding": self._prepare_embedding,
            "backup": self._prepare_backup,
        }

    def listed(self) -> dict[str, Any]:
        settings = [
            {
                "key": s.key,
                "label": s.label,
                "help": s.help,
                "value": getattr(getattr(self.cfg, s.section), s.name),
                "choices": list(s.choices),
                "low": s.low,
                "high": s.high,
            }
            for s in SETTINGS
        ]
        restart = {"vault": self.cfg.vault.as_posix(), "host": self.cfg.host, "port": self.cfg.port}
        download = self._download.shown() if self._download else None
        return {"settings": settings, "needs_restart": restart, "download": download}

    def change(self, changes: dict[str, Any]) -> None:
        """Validate, try and apply every change, then save. Raises SettingsError, having changed nothing. A model that
        has to be downloaded is tried and applied once it's there; `listed` shows how that goes."""
        by_section: Changes = {}
        for key, value in changes.items():
            setting = BY_KEY.get(key)
            if setting is None:
                raise SettingsError(f"{key} can't be changed here")
            by_section.setdefault(setting.section, {})[setting.name] = _checked(setting, value, self.cfg)
        with self._lock:
            busy = self._download if self._download and self._download.running else None
            if busy and busy.sections & by_section.keys():
                raise SettingsError(f"{busy.model} is still downloading: wait for it, or cancel it first")
            later = self._to_download(by_section)
            if busy and later:
                raise SettingsError(f"{busy.model} is still downloading: one at a time")
            self._apply({section: values for section, values in by_section.items() if section not in later})
            if later:
                self._download = ModelDownload(later, self._apply_downloaded)
                self._download.start()
            elif not busy:
                self._download = None

    def cancel_download(self) -> None:
        if self._download:
            self._download.cancel()

    def _to_download(self, by_section: Changes) -> dict[str, tuple[OpenAICompatModels, dict[str, Any]]]:
        """The sections that name a model Ollama doesn't have yet. Sets each model's name to the one Ollama knows."""
        later = {}
        for section in MODEL_SECTIONS:
            values = by_section.get(section, {})
            config = replace(getattr(self.cfg, section), **values)
            if config.backend != "openai" or not values.keys() & {"backend", "base_url", "model"}:
                continue
            server = OpenAICompatModels(config.base_url)
            have = server.models()
            if have is None or has_model(have, config.model) or not config.model or not server.is_ollama():
                continue  # there, or not ours to get: trying it says what's wrong
            values["model"] = name_to_use(config.model, have)
            if not has_model(have, values["model"]):
                later[section] = (server, values)
        return later

    def _apply_downloaded(self, by_section: Changes) -> None:
        with self._lock:
            self._apply(by_section)

    def _apply(self, by_section: Changes) -> None:
        new = {section: replace(getattr(self.cfg, section), **values) for section, values in by_section.items()}
        stt = new.get("stt", self.cfg.stt)
        if stt.language not in ("", "en") and stt_backends.english_only(stt):
            raise SettingsError(f"The Whisper model {stt.model} only hears English. Choose one without .en.")
        switches = [self._tried(section, new[section], set(values)) for section, values in by_section.items()]
        for switch in switches:  # everything loaded; nothing can fail from here
            switch()
        for section, config in new.items():
            setattr(self.cfg, section, config)
            self.services.health.fine(PART[section])
        if by_section:
            self.cfg.save(by_section)

    def _tried(self, section: str, config: Any, names: set[str]) -> Switch:
        """Build and try the new part; return how to switch to it."""
        try:
            return self._prepare[section](config, names)
        except (LlmError, EmbedError) as e:
            raise SettingsError(f"{section}: the model can't be used: {e}") from e
        except Exception as e:
            raise SettingsError(f"{section}: {e}") from e

    def _prepare_stt(self, config: Any, _names: set[str]) -> Switch:
        stt = stt_backends.make_stt(config)
        stt.load()
        return lambda: self.services.pipeline.use_speech(stt=stt)

    def _prepare_tts(self, config: Any, _names: set[str]) -> Switch:
        tts = tts_backends.make_tts(config)
        tts.load()
        return lambda: self.services.pipeline.use_speech(tts=tts)

    def _prepare_llm(self, config: Any, _names: set[str]) -> Switch:
        llm = make_llm(config)
        if llm:
            check_llm(make_llm(_patient(config)) or llm)
        return lambda: self.services.assistant.use_llm(llm)

    def _prepare_embedding(self, config: Any, names: set[str]) -> Switch:
        assistant = self.services.assistant
        if names == {"min_similarity"}:
            return lambda: assistant.use_min_similarity(config.min_similarity)
        embedder = make_embedder(config)
        if embedder:
            check_embedder(make_embedder(_patient(config)) or embedder)

        def switch() -> None:
            assistant.use_min_similarity(config.min_similarity)
            self.services.memory.use_embedder(embedder)

        return switch

    def _prepare_backup(self, config: Any, _names: set[str]) -> Switch:
        folder = config.dir
        if folder and not Path(folder).expanduser().is_dir():
            raise SettingsError(f"{folder} isn't a folder (create it first, on the drive you back up to)")
        backup = self.services.backup

        def switch() -> None:
            backup.folder = folder
            if folder:  # the first backup now, not tomorrow
                threading.Thread(target=_back_up, args=(backup,), name="mymind-backup-now", daemon=True).start()

        return switch


def _patient(config: Any) -> Any:
    """The same model, given time to load."""
    return replace(config, timeout_s=max(config.timeout_s, LOAD_S))


def _back_up(backup: Backup) -> None:
    try:
        backup.run()
    except BackupError as e:
        log.warning("backup: %s", e)


def _checked(setting: Setting, value: Any, cfg: Config) -> Any:
    current = getattr(getattr(cfg, setting.section), setting.name)
    if isinstance(current, float):
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise SettingsError(f"{setting.key} must be a number")
        value = float(value)
        if (setting.low is not None and value < setting.low) or (setting.high is not None and value > setting.high):
            raise SettingsError(f"{setting.key} must be between {setting.low} and {setting.high}")
        return value
    if not isinstance(value, str):
        raise SettingsError(f"{setting.key} must be text")
    value = value.strip()
    if setting.choices and value not in setting.choices:
        raise SettingsError(f"{setting.key} must be one of {', '.join(setting.choices)}")
    return value
