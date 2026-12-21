"""The server app: the clients' API and the web UI. Everything except the web page, /api/health, /api/pair and
/api/login needs a paired device."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from .. import __version__
from ..config import Config
from ..core.service import MemoryService
from ..interview import QuestionSource
from ..nlu.parser import Parser
from ..speech.stt import STT
from ..speech.tts import TTS
from . import api, web
from .auth import Devices
from .settings import LiveSettings
from .startup import Parts, start


def create_app(  # noqa: PLR0913 - keyword-only: one per part a test or tool can swap in
    cfg: Config,
    *,
    memory: MemoryService | None = None,
    stt: STT | None = None,
    tts: TTS | None = None,
    parser: Parser | None = None,
    watch: bool = True,
    announce_on: Sequence[str] | None = None,
    questions: QuestionSource | None = None,
) -> FastAPI:
    """`announce_on`: the addresses to announce the server at (None: all of this computer's)."""
    parts = Parts(memory, stt, tts, parser, watch, announce_on, questions)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        services, stop = await asyncio.to_thread(start, cfg, parts)
        app.state.services = services
        app.state.settings = LiveSettings(services)
        try:
            yield
        finally:
            stop()

    app = FastAPI(title="MyMind", version=__version__, lifespan=lifespan)
    app.state.devices = Devices(cfg.state_dir)
    app.include_router(web.router)
    app.include_router(api.router)
    app.mount("/static", StaticFiles(directory=web.STATIC), name="static")
    return app
