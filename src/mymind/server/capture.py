"""The voice capture protocol over a WebSocket.

client: {"type":"start","sample_rate":16000,"format":"pcm_s16le","spoken_at":ISO-8601,"speak":true}
        ("speak": false for a capture saved offline and sent later: no spoken reply)
client: binary PCM chunks, streamed while the user speaks
client: {"type":"end"}                      (or {"type":"cancel"})
server: {"type":"transcript","text":…}
server: {"type":"reply","text":…,"asks":true|false,"waits_s":seconds|null,"matches":[…]}
server: {"type":"audio","sample_rate":…,"format":"pcm_s16le","bytes":n}, then n bytes   (per sentence)
server: {"type":"done","timings":{…},"audio_saved":path|null}
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect

from ..speech.audio import SAMPLE_RATE, float_to_pcm16, pcm16_to_float
from .pipeline import Pipeline, Turn

log = logging.getLogger(__name__)

MAX_CAPTURE_S = 300
PCM_FORMAT = "pcm_s16le"


class ProtocolError(Exception):
    pass


class CancelledError(Exception):
    pass


@dataclass
class CaptureRequest:
    spoken_at: datetime | None = None
    speak: bool = True
    chunks: list[bytes] = field(default_factory=list)
    size: int = 0
    ended_at: float = 0.0

    def add(self, chunk: bytes) -> None:
        self.size += len(chunk)
        if self.size > MAX_CAPTURE_S * SAMPLE_RATE * 2:
            raise ProtocolError("capture too long")
        self.chunks.append(chunk)

    @property
    def pcm(self) -> bytes:
        return b"".join(self.chunks)


def _parse_start(data: dict[str, Any]) -> datetime | None:
    if data.get("sample_rate", SAMPLE_RATE) != SAMPLE_RATE or data.get("format", PCM_FORMAT) != PCM_FORMAT:
        raise ProtocolError(f"expected {SAMPLE_RATE} Hz {PCM_FORMAT}")
    try:
        return datetime.fromisoformat(data["spoken_at"]) if data.get("spoken_at") else None
    except ValueError:
        return None


class CaptureSession:
    """Handles one capture on an accepted, authenticated WebSocket."""

    def __init__(self, ws: WebSocket, pipeline: Pipeline, device: str):
        self.ws = ws
        self.pipeline = pipeline
        self.device = device

    async def run(self) -> None:
        try:
            request = await self._receive()
            turn = await asyncio.to_thread(
                self.pipeline.hear, pcm16_to_float(request.pcm), self.device, request.spoken_at
            )
            await self.ws.send_json({"type": "transcript", "text": turn.transcript})
            await self._reply(turn, request.ended_at, speak=request.speak)
            log.info("capture from %s: %r (%s)", self.device, turn.transcript, turn.timings)
        except CancelledError:
            await self.ws.send_json({"type": "done", "cancelled": True})
        except ProtocolError as e:
            await self.ws.send_json({"type": "error", "message": str(e)})
        except WebSocketDisconnect:
            log.info("client %s disconnected mid-capture", self.device)
            return
        await self.ws.close()

    async def _receive(self) -> CaptureRequest:
        request = CaptureRequest()
        while True:
            msg = await self.ws.receive()
            if msg["type"] == "websocket.disconnect":
                raise WebSocketDisconnect()
            if msg.get("bytes") is not None:
                request.add(msg["bytes"])
                continue
            data = json.loads(msg.get("text") or "{}")
            match data.get("type"):
                case "start":
                    request.spoken_at = _parse_start(data)
                    request.speak = data.get("speak", True) is not False
                case "cancel":
                    raise CancelledError
                case "end":
                    request.ended_at = time.perf_counter()
                    return request
                case other:
                    raise ProtocolError(f"unexpected message type {other!r}")

    async def _reply(self, turn: Turn, ended_at: float, *, speak: bool) -> None:
        reply = {
            "type": "reply",
            "text": turn.reply,
            "asks": turn.asks,
            "waits_s": turn.waits_s,
            "matches": turn.matches,
        }
        await self.ws.send_json(reply)
        started = time.perf_counter()
        first_audio_at: float | None = None
        sentences = self.pipeline.speak(turn.reply, self.device) if speak else iter(())
        while (item := await asyncio.to_thread(next, sentences, None)) is not None:
            audio, rate = item
            if first_audio_at is None:
                first_audio_at = time.perf_counter()
            await self.ws.send_json(
                {"type": "audio", "sample_rate": rate, "format": PCM_FORMAT, "bytes": audio.size * 2}
            )
            await self.ws.send_bytes(float_to_pcm16(audio))
        if first_audio_at is not None:
            turn.timings["tts_first_ms"] = round((first_audio_at - started) * 1000, 1)
            # From the closing tap's "end" message to the first reply audio leaving the server
            turn.timings["server_to_first_audio_ms"] = round((first_audio_at - ended_at) * 1000, 1)
        await self.ws.send_json({"type": "done", "timings": turn.timings, "audio_saved": turn.audio_path})
