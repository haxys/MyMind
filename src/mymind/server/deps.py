"""What every route needs: the running services, and who is asking (a paired device)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated

from fastapi import Depends, HTTPException, Request

from ..assistant import Assistant
from ..config import Config
from ..core.backup import Backup
from ..core.service import MemoryService
from .auth import Devices
from .health import Health
from .pipeline import Pipeline

if TYPE_CHECKING:
    from .settings import LiveSettings

COOKIE = "mymind"
CSRF_HEADER = "x-mymind"  # a page on another site can't add a custom header to a request without CORS
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


@dataclass
class Services:
    """The running server's parts."""

    cfg: Config
    memory: MemoryService
    assistant: Assistant
    pipeline: Pipeline
    backup: Backup
    health: Health


def bearer_token(headers: Mapping[str, str], query: Mapping[str, str]) -> str | None:
    auth = headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return query.get("token")


def get_services(request: Request) -> Services:
    services: Services = request.app.state.services
    return services


def require_device(request: Request) -> str:
    """Apps send their token as a bearer header; browsers send it in a cookie, and must prove a change is theirs."""
    devices: Devices = request.app.state.devices
    token = bearer_token(request.headers, request.query_params)
    from_browser = token is None and COOKIE in request.cookies
    device = devices.verify(token or request.cookies.get(COOKIE))
    if not device:
        raise HTTPException(401, "not paired")
    if from_browser and request.method not in SAFE_METHODS and CSRF_HEADER not in request.headers:
        raise HTTPException(403, "missing X-MyMind header")
    return device


def get_settings(request: Request) -> LiveSettings:
    settings: LiveSettings = request.app.state.settings
    return settings


def get_devices(request: Request) -> Devices:
    devices: Devices = request.app.state.devices
    return devices


ServicesDep = Annotated[Services, Depends(get_services)]
DeviceDep = Annotated[str, Depends(require_device)]
DevicesDep = Annotated[Devices, Depends(get_devices)]
SettingsDep = Annotated["LiveSettings", Depends(get_settings)]
