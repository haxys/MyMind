"""The API the clients use: pairing, status, search, typed text and the voice capture stream."""

from __future__ import annotations

import logging
from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, HTTPException, WebSocket
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel

from .. import __version__
from ..core.index import SearchFilters
from .auth import Devices, PairingError
from .capture import CaptureSession
from .deps import DeviceDep, DevicesDep, ServicesDep, bearer_token

log = logging.getLogger(__name__)

MAX_RESULTS = 50
router = APIRouter()


class PairRequest(BaseModel):
    code: str
    device: str


class TextRequest(BaseModel):
    text: str


@router.get("/api/health")
def health() -> dict[str, Any]:
    return {"ok": True, "name": "mymind", "version": __version__}


@router.post("/api/pair")
def pair(req: PairRequest, devices: DevicesDep) -> dict[str, str]:
    try:
        token = devices.redeem(req.code, req.device)
    except PairingError as e:
        raise HTTPException(403, str(e)) from e
    log.info("paired device %r", req.device)
    return {"token": token, "device": req.device.strip()}


@router.get("/api/status")
def status(device: DeviceDep, s: ServicesDep) -> dict[str, Any]:
    llm, embedder = s.assistant.llm, s.memory.embedder
    return {
        "device": device,
        "notes": s.memory.index.count(),
        "stt": s.pipeline.stt.name,
        "tts": s.pipeline.tts.name,
        "llm": llm.name if llm else "none (rules only)",
        "embedding": embedder.name if embedder else "none (keyword search only)",
        "degraded": s.health.listed(),
        "backup": jsonable_encoder(asdict(s.backup.status())),
        "version": __version__,
    }


@router.get("/api/find")
def find(  # noqa: PLR0913 - one parameter per query-string filter
    *,
    _device: DeviceDep,
    s: ServicesDep,
    q: str = "",
    type: str | None = None,
    person: str | None = None,
    place: str | None = None,
    since: str | None = None,
    until: str | None = None,
    n: int = 10,
) -> dict[str, Any]:
    filters = SearchFilters(
        type=type, people=(person,) if person else (), places=(place,) if place else (), since=since, until=until
    )
    hits = s.memory.find(q, filters, limit=min(n, MAX_RESULTS))
    return {"results": [h.as_dict() for h in hits]}


@router.post("/api/text")
def text(req: TextRequest, device: DeviceDep, s: ServicesDep) -> dict[str, Any]:
    """A typed "transcript" goes through the same pipeline as speech."""
    reply = s.pipeline.respond(req.text.strip(), device)
    matches = [asdict(m) for m in reply.matches]
    return {
        "transcript": req.text,
        "reply": reply.text,
        "asks": reply.asks,
        "waits_s": reply.waits_s,
        "matches": matches,
    }


@router.post("/api/ask")
def ask(req: TextRequest, device: DeviceDep, s: ServicesDep) -> dict[str, Any]:
    """A question, only answered: unlike /api/text, nothing said here is ever saved."""
    reply = s.pipeline.ask(req.text.strip(), device)
    return {"reply": reply.text, "matches": [asdict(m) for m in reply.matches], "how": reply.how}


@router.websocket("/api/capture")
async def capture(ws: WebSocket) -> None:
    devices: Devices = ws.app.state.devices
    device = devices.verify(bearer_token(ws.headers, ws.query_params))
    if not device:
        await ws.close(code=4401, reason="not paired")
        return
    await ws.accept()
    await CaptureSession(ws, ws.app.state.services.pipeline, device).run()
