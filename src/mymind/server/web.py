"""The web UI: a static page, plus the API it uses to browse, edit and look after the vault."""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Response
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ..certs import fingerprint
from ..core.index import SearchFilters
from ..core.markdown import split_frontmatter
from ..core.merging import ClashError, merge
from ..core.renaming import TitleTakenError
from ..core.service import MemoryService
from ..core.undo import signed
from ..saying import replies_for
from ..speech.stt import english_only
from .auth import PairingError
from .deps import COOKIE, DeviceDep, DevicesDep, ServicesDep, SettingsDep
from .settings import SettingsError
from .tls import ensure_cert

STATIC = Path(__file__).parent / "static"
SESSION_S = 365 * 24 * 3600
MAX_NOTES = 200
CSP = "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
SHOWN = ("id", "path", "title", "type", "created", "occurred", "summary")
PAGE_HEADERS = {"Content-Security-Policy": CSP, "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer"}

router = APIRouter()


class LanguageRequest(BaseModel):
    language: str = Field(pattern=r"^(?:[a-z]{2,3})?$")  # "de"; empty: the server's


class LoginRequest(BaseModel):
    code: str
    device: str


class NoteWrite(BaseModel):
    path: str
    text: str
    version: str | None  # the version this edit started from; None for a new note
    base: str | None = None  # its text, so that an edit made meanwhile can be combined with this one


class SettingsChange(BaseModel):
    changes: dict[str, Any]


class Resummarize(BaseModel):
    path: str
    version: str  # the version you're looking at: a summary you edited since isn't replaced unseen


class BringUp(BaseModel):
    path: str
    version: str
    wanted: bool


class RestoreRequest(BaseModel):
    path: str
    sha: str


def version_of(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def note_path(memory: MemoryService, path: str) -> str:
    """The vault-relative path of a markdown note, or a 400 for anything else (outside the vault, .git, not .md)."""
    try:
        rel = memory.vault.rel(memory.vault.abs(path))
    except ValueError as e:
        raise HTTPException(400, "not a note in the vault") from e
    if not rel or rel == "." or not memory.vault.is_note_path(memory.vault.abs(rel)):
        raise HTTPException(400, "not a note in the vault")
    return rel


def _read(memory: MemoryService, rel: str) -> str | None:
    try:
        return memory.vault.read(rel)
    except FileNotFoundError:
        return None


def _check_version(memory: MemoryService, rel: str, version: str) -> None:
    """Refuse if the note isn't the version you're looking at."""
    current = _read(memory, rel)
    if current is None:
        raise HTTPException(404, "no such note")
    if version_of(current) != version:
        raise HTTPException(409, "the note changed since you opened it; reload it and try again")


def _backlinks(memory: MemoryService, note_id: str | None) -> list[dict[str, Any]]:
    """Notes that link to this one, or list it as a person, place or project; newest first."""
    if not note_id:
        return []
    out: dict[str, dict[str, Any]] = {}
    for back in memory.index.backlinks(note_id):
        row = memory.index.get(back["id"])
        if row and (row.path not in out or back["reason"]):  # one card linking twice is listed once, with its reason
            out[row.path] = {
                "path": row.path,
                "title": row.title,
                "type": row.type,
                "date": row.day or "",
                "reason": back["reason"],
            }
    return sorted(out.values(), key=lambda b: (b["date"], b["title"].lower()), reverse=True)  # newest first


def _read_version(memory: MemoryService, rel: str, sha: str) -> str | None:
    return memory.history.read_of(sha, rel) if memory.history else None


def _saved(memory: MemoryService, rel: str, text: str, message: str, device: str) -> dict[str, str]:
    """Save a note; `path` is where it is now, since a new title can rename its file."""
    try:
        path = memory.save(rel, text, message, device)
    except TitleTakenError as e:
        raise HTTPException(409, f'there is already a page called "{e}"; choose another title') from e
    return {"path": path, "version": version_of(memory.vault.read(path))}


@router.get("/", include_in_schema=False)
def page() -> FileResponse:
    return FileResponse(STATIC / "index.html", headers=PAGE_HEADERS)


# ------------------------------------------------------------ session
@router.post("/api/login")
def login(req: LoginRequest, response: Response, devices: DevicesDep) -> dict[str, str]:
    """Pair this browser with a code from `mymind pair` or another paired device; the token stays in a cookie."""
    try:
        token = devices.redeem(req.code, req.device)
    except PairingError as e:
        raise HTTPException(403, str(e)) from e
    response.set_cookie(COOKIE, token, max_age=SESSION_S, httponly=True, secure=True, samesite="strict")
    return {"device": req.device.strip()}


@router.post("/api/logout")
def logout(device: DeviceDep, devices: DevicesDep, response: Response) -> dict[str, bool]:
    devices.revoke(device)
    response.delete_cookie(COOKIE, httponly=True, secure=True, samesite="strict")
    return {"ok": True}


# ------------------------------------------------------------ notes
@router.get("/api/notes")
def notes(_device: DeviceDep, s: ServicesDep, q: str = "", type: str | None = None, n: int = 50) -> dict[str, Any]:
    limit = max(1, min(n, MAX_NOTES))
    if q.strip():
        hits = s.memory.find(q, SearchFilters(type=type), limit)
        found = [{**{k: h.note.as_dict()[k] for k in SHOWN}, "snippet": h.snippet} for h in hits]
    else:
        found = [{k: row.as_dict()[k] for k in SHOWN} for row in s.memory.index.recent(limit, type)]
    return {"notes": found}


@router.get("/api/note")
def note(_device: DeviceDep, s: ServicesDep, path: str, version: str | None = None) -> dict[str, Any]:
    rel = note_path(s.memory, path)
    text = _read_version(s.memory, rel, version) if version else _read(s.memory, rel)
    if text is None:
        raise HTTPException(404, "no such note")
    row = s.memory.index.at(rel)
    meta, body = split_frontmatter(text)
    return {
        "path": rel,
        "title": row.title if row else Path(rel).stem,
        "text": text,
        "version": version_of(text),
        "meta": jsonable_encoder(meta),
        "body": body,
        "links": [asdict(link) for link in s.memory.links(text)],
        "backlinks": _backlinks(s.memory, row.id if row else None),
        "stale": version is None and s.memory.is_stale(rel),  # transcript corrected after you edited the summary
    }


@router.put("/api/note")
def save(req: NoteWrite, device: DeviceDep, s: ServicesDep) -> dict[str, Any]:
    """Save your edit. If the note was changed since you opened it, both edits are kept (`combined`), unless they
    change the same part."""
    rel = note_path(s.memory, req.path)
    with s.memory.alone():
        current = _read(s.memory, rel)
        text = _combined(req, current)
        saved = _saved(s.memory, rel, text, f"{'add' if current is None else 'edit'}: {rel}", device)
    return {**saved, "combined": current is not None and version_of(current) != req.version}


def _combined(req: NoteWrite, current: str | None) -> str:
    """The text to save: yours, with any change made to the note since you opened it."""
    if current is None and req.version is None:
        return req.text
    if current is None or req.version is None:
        raise HTTPException(409, "the note was added, moved or deleted since you opened it; copy your text and reload")
    if version_of(current) == req.version:
        return req.text
    try:
        if req.base is None or version_of(req.base) != req.version:
            raise ClashError
        return merge(req.base, req.text, current)
    except ClashError as e:
        raise HTTPException(
            409, "the same part of this note was changed since you opened it; copy your text, reload and edit again"
        ) from e


@router.delete("/api/note")
def delete(device: DeviceDep, s: ServicesDep, path: str, version: str) -> dict[str, str | None]:
    """Delete a note, if it's still the version you're looking at. `restore`: the version that puts it back."""
    rel = note_path(s.memory, path)
    with s.memory.alone():
        _check_version(s.memory, rel, version)
        s.memory.delete(rel, signed(f"delete: {rel}", device))
    versions = s.memory.history.log(limit=2, path=rel) if s.memory.history else []
    return {"restore": versions[1].sha if len(versions) > 1 else None}  # the one before the deletion


@router.post("/api/me")
def about_me(device: DeviceDep, devices: DevicesDep, s: ServicesDep) -> dict[str, str]:
    """Your About Me page, made the first time (design §8.2)."""
    say = replies_for(devices.language(device) or s.cfg.stt.language)
    return {"path": s.memory.about_me(say("about_me_title"), device)}


@router.post("/api/resummarize")
def resummarize(req: Resummarize, device: DeviceDep, s: ServicesDep) -> dict[str, str]:
    rel = note_path(s.memory, req.path)
    with s.memory.alone():
        _check_version(s.memory, rel, req.version)
        s.memory.resummarize(rel, signed(f"resummarize: {rel}", device))
    return {"path": rel, "version": version_of(s.memory.vault.read(rel))}


@router.post("/api/bring-up")
def bring_up(req: BringUp, device: DeviceDep, s: ServicesDep) -> dict[str, str]:
    """Let replays and interviews bring this note up, or not."""
    rel = note_path(s.memory, req.path)
    with s.memory.alone():
        _check_version(s.memory, rel, req.version)
        s.memory.bring_up(rel, req.wanted, device)
    return {"path": rel, "version": version_of(s.memory.vault.read(rel))}


@router.get("/api/history")
def history(_device: DeviceDep, s: ServicesDep, path: str, n: int = 50) -> dict[str, Any]:
    rel = note_path(s.memory, path)
    commits = s.memory.history.log_of(rel, max(1, min(n, MAX_NOTES))) if s.memory.history else []
    return {"versions": [{"sha": c.sha, "message": c.message, "time": c.time} for c in commits]}


@router.post("/api/restore")
def restore(req: RestoreRequest, device: DeviceDep, s: ServicesDep) -> dict[str, str]:
    rel = note_path(s.memory, req.path)
    text = _read_version(s.memory, rel, req.sha)
    if text is None:
        raise HTTPException(404, "no such version")
    return _saved(s.memory, rel, text, f"restore: {rel} to {req.sha[:8]}", device)


# ------------------------------------------------------------ devices
@router.get("/api/devices")
def list_devices(device: DeviceDep, devices: DevicesDep, s: ServicesDep) -> dict[str, Any]:
    listed = [{"name": name, **info, "this": name == device} for name, info in devices.list().items()]
    return {"devices": sorted(listed, key=lambda d: d["name"].lower()), "language": s.cfg.stt.language}


@router.post("/api/devices/code")
def new_code(_device: DeviceDep, devices: DevicesDep, s: ServicesDep) -> dict[str, str]:
    cert, _ = ensure_cert(s.cfg.state_dir)
    return {"code": devices.new_code(), "fingerprint": fingerprint(cert.read_text(encoding="utf-8"))}


@router.delete("/api/devices/{name}")
def revoke(name: str, _device: DeviceDep, devices: DevicesDep) -> dict[str, bool]:
    if not devices.revoke(name):
        raise HTTPException(404, "no such device")
    return {"ok": True}


@router.put("/api/devices/{name}/language")
def set_language(
    name: str, req: LanguageRequest, _device: DeviceDep, devices: DevicesDep, s: ServicesDep
) -> dict[str, Any]:
    model = s.cfg.stt.model
    if req.language and req.language != "en" and english_only(s.cfg.stt):
        raise HTTPException(409, f"The Whisper model {model} only hears English. Choose one without .en, like small.")
    if not devices.set_language(name, req.language or None):
        raise HTTPException(404, "no such device")
    return {"ok": True, "language": req.language or s.cfg.stt.language}


# ------------------------------------------------------------ settings
@router.get("/api/settings")
def settings(_device: DeviceDep, live: SettingsDep) -> dict[str, Any]:
    return live.listed()


@router.put("/api/settings")
def change_settings(req: SettingsChange, _device: DeviceDep, live: SettingsDep) -> dict[str, Any]:
    """Each change is tried first (a new model must load or answer); if any fails, nothing changes."""
    try:
        live.change(req.changes)
    except SettingsError as e:
        raise HTTPException(400, str(e)) from e
    return live.listed()


@router.delete("/api/settings/download")
def cancel_download(_device: DeviceDep, live: SettingsDep) -> dict[str, Any]:
    """Stop downloading a model; the one in use stays."""
    live.cancel_download()
    return live.listed()
