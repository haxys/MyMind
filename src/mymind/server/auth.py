"""Device pairing and tokens. Only paired devices can talk to the server."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any

CODE_TTL_S = 300
MAX_ATTEMPTS = 5
DEVICE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.-]{0,39}$")


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


class PairingError(Exception):
    pass


class Devices:
    """devices.json holds token hashes (never tokens); pairing.json holds the pending code's hash."""

    def __init__(self, state_dir: Path):
        self.state_dir = Path(state_dir)
        self.devices_path = self.state_dir / "devices.json"
        self.pairing_path = self.state_dir / "pairing.json"
        self._lock = threading.Lock()

    def _load(self, path: Path) -> dict[str, Any]:
        try:
            data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
            return data
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def _save(self, path: Path, data: dict[str, Any]) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.chmod(0o600)
        tmp.replace(path)

    # ------------------------------------------------------------ pairing
    def new_code(self, ttl_s: int = CODE_TTL_S) -> str:
        code = f"{secrets.randbelow(10**6):06d}"
        with self._lock:
            self._save(self.pairing_path, {"code_sha256": _sha(code), "expires": time.time() + ttl_s, "attempts": 0})
        return code

    def redeem(self, code: str, device: str) -> str:
        """Exchange a valid pairing code for a new device token."""
        device = device.strip()
        if not DEVICE_NAME_RE.match(device):
            raise PairingError("device name must be 1-40 letters, digits, spaces, dots, dashes or underscores")
        with self._lock:
            p = self._load(self.pairing_path)
            if not p or time.time() > p.get("expires", 0):
                raise PairingError("no pairing code is active; run `mymind pair` on the server")
            if not hmac.compare_digest(_sha(code.strip()), p["code_sha256"]):
                p["attempts"] = p.get("attempts", 0) + 1
                if p["attempts"] >= MAX_ATTEMPTS:
                    self.pairing_path.unlink(missing_ok=True)
                    raise PairingError("too many wrong codes; run `mymind pair` again")
                self._save(self.pairing_path, p)
                raise PairingError("wrong pairing code")
            self.pairing_path.unlink(missing_ok=True)  # single use
            token = secrets.token_urlsafe(32)
            devices = self._load(self.devices_path)
            devices[device] = {"token_sha256": _sha(token), "paired": time.time(), "last_seen": None}
            self._save(self.devices_path, devices)
            return token

    # ------------------------------------------------------------ tokens
    def verify(self, token: str | None) -> str | None:
        """Return the device name for a valid token, else None."""
        if not token:
            return None
        h = _sha(token)
        with self._lock:
            devices = self._load(self.devices_path)
            for name, d in devices.items():
                if hmac.compare_digest(d["token_sha256"], h):
                    d["last_seen"] = time.time()
                    self._save(self.devices_path, devices)
                    return str(name)
        return None

    def list(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {
                k: {kk: vv for kk, vv in v.items() if kk != "token_sha256"}
                for k, v in self._load(self.devices_path).items()
            }

    def language(self, device: str) -> str | None:
        """The language `device` was given, or None for the server's."""
        with self._lock:
            language = self._load(self.devices_path).get(device, {}).get("language")
        return str(language) if language else None

    def set_language(self, device: str, language: str | None) -> bool:
        """Give `device` its own language (None: the server's). False if there is no such device."""
        with self._lock:
            devices = self._load(self.devices_path)
            if device not in devices:
                return False
            if language:
                devices[device]["language"] = language
            else:
                devices[device].pop("language", None)
            self._save(self.devices_path, devices)
            return True

    def revoke(self, device: str) -> bool:
        with self._lock:
            devices = self._load(self.devices_path)
            if device in devices:
                del devices[device]
                self._save(self.devices_path, devices)
                return True
            return False
