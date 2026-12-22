"""Starting the server's parts, and stopping them, in order. Anything not given is built from the config."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import timedelta

from .. import __version__
from ..assistant import Assistant
from ..config import Config
from ..core.backup import Backup, keep_backing_up, system_backup
from ..core.service import MemoryService
from ..discovery import Announcer
from ..interview import QuestionSource
from ..net import WILDCARDS, this_computer_only
from ..nlu.embed import make_embedder
from ..nlu.llm import LlmClient, LlmError, make_llm
from ..nlu.llm import check as check_llm
from ..nlu.parser import Parser
from ..nlu.phrasebook import phrases_for
from ..questions import ModelQuestions, VaultQuestions
from ..saying import REPLIES, Replies, replies_for
from ..speech.stt import STT, make_stt
from ..speech.tts import TTS, make_tts
from .auth import Devices
from .deps import Services
from .health import Health
from .pipeline import Pipeline

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Parts:
    """Parts to use instead of the configured ones (tests, and tools that run the server in-process)."""

    memory: MemoryService | None = None
    stt: STT | None = None
    tts: TTS | None = None
    parser: Parser | None = None
    watch: bool = True  # reindex on outside edits
    announce_on: Sequence[str] | None = None  # the addresses to announce the server at (None: all of this computer's)
    questions: QuestionSource | None = None  # what "ask me something" asks about


def start(cfg: Config, parts: Parts) -> tuple[Services, Callable[[], None]]:
    """Start everything; returns the services and how to stop them. Slow parts (models) load in the background and
    report to `Services.health`, so the server answers at once."""
    health = Health()
    memory = parts.memory or _memory(cfg)
    log.info("index: %s", memory.scan())
    if parts.watch:
        memory.start_watching()
    stt, tts = parts.stt or make_stt(cfg.stt), parts.tts or make_tts(cfg.tts)
    _in_background("mymind-stt", _load, "stt", stt, health)  # the first load may be a download
    _in_background("mymind-tts", _load, "tts", tts, health)
    parser = parts.parser or Parser(make_llm(cfg.llm))
    if parser.llm is not None:
        _in_background("mymind-llm", _warm_up, parser.llm, health)
    if memory.embedder is not None:
        _in_background("mymind-embed", _embed_cards, memory, health)

    def replies(language: str) -> Replies:
        return replies_for(language, cfg.state_dir / REPLIES)

    assistant = Assistant(
        memory,
        parser,
        cfg.embedding.min_similarity,
        questions=parts.questions
        or ModelQuestions(
            memory.index,
            VaultQuestions(memory.index, cfg.state_dir / "interview.json"),
            lambda: parser.llm,  # the model in use: settings can switch it
            temperature=cfg.llm.answer_temperature,
            replies=replies,
        ),
        interview_wait=timedelta(seconds=cfg.interview.wait_s),
        replies=replies,
        answer_temperature=cfg.llm.answer_temperature,
    )
    devices = Devices(cfg.state_dir)
    pipeline = Pipeline(
        memory,
        stt,
        tts,
        assistant,
        keep_audio=cfg.audio.keep,
        language_of=lambda device: devices.language(device) or cfg.stt.language,
        voice_for=lambda language: cfg.tts.voices.get(language),  # noqa: PLW0108 - settings may replace cfg.tts
    )
    backup = Backup(
        cfg.vault, cfg.state_dir, cfg.backup.dir, warn_after_days=cfg.backup.warn_after_days, system=system_backup()
    )
    stop_backups = threading.Event()
    _in_background("mymind-backup", keep_backing_up, backup, stop_backups)
    announcer = _announce(cfg, parts.announce_on)

    def stop() -> None:
        stop_backups.set()
        if announcer:
            announcer.stop()
        pipeline.wait_for_saves()
        memory.close()

    return Services(cfg, memory, assistant, pipeline, backup, health), stop


def _memory(cfg: Config) -> MemoryService:
    return MemoryService(
        cfg.vault,
        cfg.state_dir,
        history=cfg.history.enabled,
        summarize=phrases_for("en").summary_of,
        watch_quiet_s=cfg.watch.quiet_s,
        commit_quiet_s=cfg.history.commit_quiet_s,
        embedder=make_embedder(cfg.embedding),
    )


def _in_background(name: str, target: Callable[..., object], *args: object) -> None:
    threading.Thread(target=target, args=args, name=name, daemon=True).start()


def _load(part: str, backend: STT | TTS, health: Health) -> None:
    try:
        backend.load()
        log.info("%s backend ready: %s", part, backend.name)
    except Exception as e:  # noqa: BLE001 - keep serving; /api/status reports what's wrong
        log.error("%s backend %s failed to load: %s", part, backend.name, e)
        health.problem(part, str(e))


def _warm_up(llm: LlmClient, health: Health) -> None:
    """Load the model now, so the first request doesn't wait for it; report if it isn't there."""
    try:
        check_llm(llm)
        log.info("llm ready: %s", llm.name)
    except LlmError as e:
        log.warning("llm unavailable, using rules only until it is: %s", e)
        health.problem("llm", str(e))


def _embed_cards(memory: MemoryService, health: Health) -> None:
    """Embed cards that have no vector yet (first start, edits while the server was off, a new model)."""
    done = memory.embed_missing()
    waiting = memory.index.unembedded_count()
    log.info("embedded %d card(s)", done)
    if waiting:
        health.problem("embeddings", f"{waiting} card(s) not embedded yet; searching them by keyword only")


def _announce(cfg: Config, addresses: Sequence[str] | None) -> Announcer | None:
    """Say where this server is on the home network, unless it's for this computer only or told not to."""
    if not cfg.discovery.announce or this_computer_only(cfg.host):
        return None
    from ..certs import fingerprint
    from .tls import ensure_cert

    cert, _ = ensure_cert(cfg.state_dir)
    where = addresses or ([cfg.host] if cfg.host not in WILDCARDS else None)
    try:
        return Announcer(cfg.port, fingerprint(cert.read_text(encoding="utf-8")), __version__, where).start()
    except Exception as e:  # noqa: BLE001 - no multicast here (some VPNs, containers): clients can still type the address
        log.warning("can't announce the server on the network: %s", e)
        return None
