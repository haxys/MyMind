"""A launcher for push-to-talk, with MyMind's icon, where each system keeps its apps: a small app in ~/Applications
on macOS, a Start menu shortcut on Windows, a desktop entry on Linux. Each runs `mymind-client run`, which does
nothing if the tray is running already, so opening it again is harmless.

The system's tools are injected so the logic is testable anywhere; none needs admin rights."""

from __future__ import annotations

import os
import plistlib
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from .. import __version__, powershell
from ..autostart import AutostartError, Job, Run
from ..powershell import literal

if TYPE_CHECKING:
    from PIL import Image

NAME = "MyMind"
BLUE = (37, 99, 175)  # MyMind's own colour, not one of the tray's states


def app_icon(size: int = 1024) -> Image.Image:
    """MyMind's app icon: a white ring and dot (push-to-talk, ready) on a rounded blue square."""
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    inset = size // 10  # macOS icons leave a margin round the square
    d.rounded_rectangle((inset, inset, size - inset, size - inset), radius=size // 5, fill=(*BLUE, 255))
    ring = size // 4
    d.ellipse((ring, ring, size - ring, size - ring), outline=(255, 255, 255, 255), width=max(1, size // 20))
    dot = size * 2 // 5
    d.ellipse((dot, dot, size - dot, size - dot), fill=(255, 255, 255, 255))
    return img


class Launcher(Protocol):
    def install(self, job: Job) -> Path:
        """Make (or replace) the launcher for `job`; returns where it is."""

    def uninstall(self) -> Path: ...
    def installed(self) -> bool: ...


# ------------------------------------------------------------------ macOS
class MacApp:
    """~/Applications/MyMind.app: a menu-bar app (no Dock icon) whose program runs the tray."""

    def __init__(self, home: Path):
        self.app = home / "Applications" / f"{NAME}.app"

    def install(self, job: Job) -> Path:
        shutil.rmtree(self.app, ignore_errors=True)
        contents = self.app / "Contents"
        (contents / "MacOS").mkdir(parents=True)
        (contents / "Resources").mkdir()
        info = {
            "CFBundleName": NAME,
            "CFBundleDisplayName": NAME,
            "CFBundleIdentifier": "net.mymind.client",
            "CFBundleExecutable": NAME,
            "CFBundleIconFile": NAME,
            "CFBundlePackageType": "APPL",
            "CFBundleShortVersionString": __version__,
            "LSUIElement": True,  # lives in the menu bar
            "NSMicrophoneUsageDescription": "MyMind listens while you use its push-to-talk shortcut.",
        }
        (contents / "Info.plist").write_bytes(plistlib.dumps(info))
        exports = "".join(f"export {k}={shlex.quote(v)}\n" for k, v in job.env.items())
        program = contents / "MacOS" / NAME
        program.write_text(f"#!/bin/sh\n{exports}exec {shlex.join(job.argv)}\n", encoding="utf-8")
        program.chmod(0o755)
        app_icon().save(contents / "Resources" / f"{NAME}.icns")
        return self.app

    def uninstall(self) -> Path:
        shutil.rmtree(self.app, ignore_errors=True)
        return self.app

    def installed(self) -> bool:
        return self.app.exists()


# ------------------------------------------------------------------ Linux
class DesktopEntry:
    """~/.local/share/applications/mymind.desktop, with its icon beside the other apps' icons."""

    def __init__(self, home: Path):
        share = home / ".local" / "share"
        self.entry = share / "applications" / "mymind.desktop"
        self.icon = share / "icons" / "hicolor" / "256x256" / "apps" / "mymind.png"

    def install(self, job: Job) -> Path:
        self.icon.parent.mkdir(parents=True, exist_ok=True)
        app_icon(256).save(self.icon)
        env = ["env", *(f"{k}={v}" for k, v in job.env.items())] if job.env else []
        self.entry.parent.mkdir(parents=True, exist_ok=True)
        self.entry.write_text(
            "[Desktop Entry]\n"
            "Type=Application\n"
            f"Name={NAME}\n"
            "Comment=Push-to-talk memory\n"
            f"Exec={shlex.join([*env, *job.argv])}\n"
            f"Icon={self.icon}\n"
            "Terminal=false\n"
            "Categories=Utility;\n",
            encoding="utf-8",
        )
        return self.entry

    def uninstall(self) -> Path:
        self.entry.unlink(missing_ok=True)
        self.icon.unlink(missing_ok=True)
        return self.entry

    def installed(self) -> bool:
        return self.entry.exists()


# ------------------------------------------------------------------ Windows
# Windows has no command for making a shortcut; its scripting object does it.
def make_shortcut(lnk: Path, target: str, arguments: str, icon: Path) -> str:
    """The PowerShell that makes a shortcut, with the values in the script itself."""
    return (
        "$ErrorActionPreference = 'Stop'; "
        f"$s = (New-Object -ComObject WScript.Shell).CreateShortcut({literal(str(lnk))}); "
        f"$s.TargetPath = {literal(target)}; $s.Arguments = {literal(arguments)}; "
        f"$s.IconLocation = {literal(str(icon))}; $s.Description = 'MyMind push-to-talk'; $s.Save()"
    )


class StartMenuShortcut:
    """MyMind.lnk in the Start menu's Programs folder, with MyMind's icon (kept in the client's folder). Where
    settings live (MYMIND_CLIENT_DIR) comes from the user's environment, which starting at login sets."""

    def __init__(self, appdata: Path, client_dir: Path, run: Run):
        self.lnk = appdata / "Microsoft" / "Windows" / "Start Menu" / "Programs" / f"{NAME}.lnk"
        self.icon = client_dir / "mymind.ico"
        self.run = run

    def install(self, job: Job) -> Path:
        self.icon.parent.mkdir(parents=True, exist_ok=True)
        app_icon(256).save(self.icon, sizes=[(16, 16), (32, 32), (48, 48), (256, 256)])
        self.lnk.parent.mkdir(parents=True, exist_ok=True)
        script = make_shortcut(self.lnk, job.argv[0], subprocess.list2cmdline(job.argv[1:]), self.icon)
        made = self.run(powershell.command(script))
        if made != 0:
            raise AutostartError(f"Windows wouldn't make the Start menu shortcut (PowerShell: error {made})")
        if not self.lnk.exists():
            raise AutostartError(f"PowerShell made no shortcut at {self.lnk}")
        return self.lnk

    def uninstall(self) -> Path:
        self.lnk.unlink(missing_ok=True)
        return self.lnk

    def installed(self) -> bool:
        return self.lnk.exists()


def for_this_system(home: Path | None = None) -> Launcher:  # pragma: no cover - the real system
    from ..autostart import _run
    from .config import config_dir

    home = home or Path.home()
    if sys.platform == "win32":
        return StartMenuShortcut(Path(os.environ.get("APPDATA", home / "AppData" / "Roaming")), config_dir(), _run)
    if sys.platform == "darwin":
        return MacApp(home)
    return DesktopEntry(home)
