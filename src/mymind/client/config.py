"""Client configuration (per device). The token lives in the OS keychain when available."""

from __future__ import annotations

import os
import platform
import stat
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

KEYRING_SERVICE = "mymind"


def config_dir() -> Path:
    if env := os.environ.get("MYMIND_CLIENT_DIR"):
        return Path(env).expanduser()
    system = platform.system()
    if system == "Darwin":
        return Path("~/Library/Application Support/mymind").expanduser()
    if system == "Windows":
        return Path(os.environ.get("APPDATA", "~")).expanduser() / "mymind"
    return Path(os.environ.get("XDG_CONFIG_HOME", "~/.config")).expanduser() / "mymind"


def default_shortcut() -> str:
    return "cmd+shift+space" if platform.system() == "Darwin" else "ctrl+shift+space"


@dataclass
class ClientConfig:
    server: str = ""
    device: str = field(default_factory=lambda: platform.node().split(".")[0] or "device")
    shortcut: str = field(default_factory=default_shortcut)
    mode: str = "tap"  # tap | hold
    tap_timeout_s: int = 60
    stop_on_silence: bool = False
    silence_s: float = 2.0
    input_device: str | None = None  # None = system default mic
    check_every_s: float = 30.0  # how often an idle client checks the server is still there
    retry_max_s: float = 60.0  # while it isn't: retry after 2 s, doubling up to this

    @property
    def dir(self) -> Path:
        return config_dir()

    @property
    def cert_path(self) -> Path:
        return self.dir / "server.pem"

    @property
    def queue_dir(self) -> Path:
        return self.dir / "queue"

    @classmethod
    def load(cls) -> ClientConfig:
        path = config_dir() / "client.toml"
        cfg = cls()
        if path.exists():
            data = tomllib.loads(path.read_text(encoding="utf-8"))
            for k, v in data.items():
                if k == "ptt" and isinstance(v, dict):
                    for kk, vv in v.items():
                        if hasattr(cfg, kk):
                            setattr(cfg, kk, vv)
                elif hasattr(cfg, k):
                    setattr(cfg, k, v)
        return cfg

    def save(self) -> Path:
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.dir / "client.toml"

        def q(s: str) -> str:
            return '"' + str(s).replace("\\", "\\\\").replace('"', '\\"') + '"'

        lines = [
            "# MyMind client configuration",
            f"server = {q(self.server)}",
            f"device = {q(self.device)}",
        ]
        if self.input_device:
            lines.append(f"input_device = {q(self.input_device)}")
        for name in ("check_every_s", "retry_max_s"):  # written only if changed
            if getattr(self, name) != getattr(ClientConfig, name):
                lines.append(f"{name} = {float(getattr(self, name))}")
        lines += [
            "",
            "[ptt]",
            f'shortcut = {q(self.shortcut)}   # e.g. "cmd+shift+space", "ctrl+shift+space", "f13"',
            f"mode = {q(self.mode)}               # tap (tap to start, tap to stop) | hold",
            f"tap_timeout_s = {int(self.tap_timeout_s)}       # tap mode closes the mic after this long",
            f"stop_on_silence = {'true' if self.stop_on_silence else 'false'}",
            f"silence_s = {float(self.silence_s)}",
            "",
        ]
        path.write_text("\n".join(lines), encoding="utf-8")
        return path

    # ------------------------------------------------------------ secrets
    def save_token(self, token: str) -> str:
        """Store the token in the OS keychain; fall back to a private file. Returns where it went."""
        try:
            import keyring

            keyring.set_password(KEYRING_SERVICE, self.server, token)
            (self.dir / "token").unlink(missing_ok=True)
            return "keychain"
        except Exception:  # noqa: BLE001 - keyring backends raise anything; fall back to a 0600 file
            self.dir.mkdir(parents=True, exist_ok=True)
            p = self.dir / "token"
            p.write_text(token, encoding="utf-8")
            p.chmod(stat.S_IRUSR | stat.S_IWUSR)
            return str(p)

    def load_token(self) -> str | None:
        p = self.dir / "token"
        if p.exists():
            return p.read_text(encoding="utf-8").strip()
        try:
            import keyring

            return keyring.get_password(KEYRING_SERVICE, self.server)
        except Exception:  # noqa: BLE001 - no usable keyring backend
            return None
