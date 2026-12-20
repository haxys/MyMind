"""Start the server or the client at login, without a terminal, with each system's own mechanism.

One Strategy per system: a LaunchAgent on macOS, a systemd user unit (server) or an XDG autostart entry (tray
client) on Linux, and the per-user Run key on Windows. Each writes a file or registry value and asks the system to
start it now; the system's tools are injected so the logic is testable anywhere. None needs admin rights.

A server that must run with no one logged in (a headless server, set up over SSH) starts at boot instead: a
LaunchDaemon on macOS and a lingering systemd user unit on Linux. Those need an administrator's password once.
"""

from __future__ import annotations

import getpass
import logging
import os
import platform
import plistlib
import shlex
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Protocol

NO_GUI_SESSION = 125  # launchctl: "Domain does not support specified action", as over SSH
LOG_MAX_BYTES = 5_000_000  # a log over this is moved to <name>.1 at start, so two at most are kept
ENV_PASSED_ON = ("MYMIND_STATE", "MYMIND_CLIENT_DIR")  # where settings live, if not the default

Run = Callable[[Sequence[str]], int]  # run a system command, return its exit code
Spawn = Callable[[Sequence[str], dict[str, str]], None]  # start a program in the background, detached


class AutostartError(RuntimeError):
    """The system wouldn't start the job; says why, in words."""


def label(name: str) -> str:
    """launchd's name for a job: "mymind-server" is net.mymind.server."""
    return f"net.mymind.{name.removeprefix('mymind-')}"


@dataclass(frozen=True)
class Job:
    """A program to start at login."""

    name: str  # "mymind-server" or "mymind-client"
    argv: list[str]
    log: Path
    gui: bool = False  # needs the desktop session (the tray client)
    env: dict[str, str] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return label(self.name)


@dataclass(frozen=True)
class Status:
    installed: bool
    where: str  # the file or registry value that starts it
    current: bool = False  # it starts this very job: the same program, arguments and settings


class Autostart(Protocol):
    def install(self, job: Job) -> Status: ...
    def uninstall(self, job: Job) -> Status: ...
    def status(self, job: Job) -> Status: ...


def job(name: str, args: list[str], log: Path, *, gui: bool = False) -> Job:
    """A job running this Python's `mymind` (or `mymind-client`) module with `args`, logging to `log`."""
    module = "mymind.client.cli" if name == "mymind-client" else "mymind.cli"
    env = {k: os.environ[k] for k in ENV_PASSED_ON if k in os.environ}
    return Job(name, [_python(), "-m", module, *args, "--log", str(log)], log, gui, env)


def _python() -> str:
    exe = Path(sys.executable)
    windowless = exe.with_name("pythonw.exe")  # on Windows: no console window
    return str(windowless if exe.name.lower() == "python.exe" and windowless.exists() else exe)


def for_this_system(home: Path | None = None, gui: bool = False, *, at_boot: bool = False) -> Autostart:
    """This system's way to start a job at login, or (`at_boot`, for a server) at boot with no one logged in."""
    home = home or Path.home()
    if sys.platform == "win32":  # pragma: no cover - Windows only; a server there runs once you log in
        return RunKey(WinRegistry(), _spawn)
    if sys.platform == "darwin":
        return LaunchDaemon(getpass.getuser(), home, _run) if at_boot else LaunchAgent(home, _run, os.getuid())
    if gui:
        return XdgAutostart(home, _spawn)
    return SystemdUser(home, _run, user=getpass.getuser(), at_boot=at_boot)


def _launchd_spec(job: Job) -> dict[str, object]:
    return {
        "Label": job.label,
        "ProgramArguments": job.argv,
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},  # quitting from the menu stays quit; a crash restarts
        "ThrottleInterval": 10,
        "ProcessType": "Interactive" if job.gui else "Background",
        "StandardOutPath": str(job.log),
        "StandardErrorPath": str(job.log),
        "EnvironmentVariables": job.env,
    }


# ------------------------------------------------------------------ macOS
BOOTOUT_WAIT_S = 15  # for launchd to let go of a job it was told to stop


def _bootout(run: Run, target: str) -> None:
    """Stop a loaded job, and wait until launchd has let go of it: `bootout` returns before then, and loading the
    same label meanwhile fails (error 5)."""
    if run(["launchctl", "bootout", target]) != 0:
        return  # it wasn't loaded
    deadline = time.monotonic() + BOOTOUT_WAIT_S
    while run(["launchctl", "print", target]) == 0 and time.monotonic() < deadline:
        time.sleep(0.2)


class LaunchAgent:
    """~/Library/LaunchAgents/<label>.plist, loaded with launchctl. Restarted by launchd if it crashes."""

    def __init__(self, home: Path, run: Run, uid: int):
        self.dir = home / "Library" / "LaunchAgents"
        self.run = run
        self.domain = f"gui/{uid}"

    def _plist(self, job: Job) -> Path:
        return self.dir / f"{job.label}.plist"

    def install(self, job: Job) -> Status:
        plist = self._plist(job)
        self.dir.mkdir(parents=True, exist_ok=True)
        _bootout(self.run, f"{self.domain}/{job.label}")  # an older copy, if loaded
        plist.write_bytes(plistlib.dumps(_launchd_spec(job)))
        code = self.run(["launchctl", "bootstrap", self.domain, str(plist)])
        if code != 0:
            plist.unlink(missing_ok=True)  # it would only start at the next login, and might not then either
            if code == NO_GUI_SESSION:
                raise AutostartError(
                    "macOS can't start it: no one is logged in at this Mac's screen "
                    "(over SSH, `mymind setup` starts the server at boot instead)"
                )
            raise AutostartError(f"macOS wouldn't start it (launchctl bootstrap: error {code})")
        return Status(True, str(plist), current=True)

    def uninstall(self, job: Job) -> Status:
        plist = self._plist(job)
        self.run(["launchctl", "bootout", f"{self.domain}/{job.label}"])
        plist.unlink(missing_ok=True)
        return Status(False, str(plist))

    def status(self, job: Job) -> Status:
        return _plist_status(self._plist(job), _launchd_spec(job))


class LaunchDaemon:
    """/Library/LaunchDaemons/<label>.plist: started at boot, with no one logged in, and run as `user`. The file
    must belong to root, so installing and removing it need an administrator's password (sudo)."""

    def __init__(self, user: str, home: Path, run: Run, dir_: Path = Path("/Library/LaunchDaemons")):
        self.user = user
        self.home = home
        self.run = run
        self.dir = dir_

    def _plist(self, job: Job) -> Path:
        return self.dir / f"{job.label}.plist"

    def _as_admin(self, argv: Sequence[str]) -> int:
        return self.run(["sudo", *argv])

    def _spec(self, job: Job) -> dict[str, object]:
        spec = _launchd_spec(job)
        spec["UserName"] = self.user  # not root
        spec["EnvironmentVariables"] = {"HOME": str(self.home), **job.env}
        return spec

    def install(self, job: Job, *, start_now: bool = True) -> Status:
        """Set `job` to start at boot, and start it now unless `start_now` is False (launchd loads it at boot)."""
        spec = self._spec(job)
        job.log.parent.mkdir(parents=True, exist_ok=True)
        job.log.touch()  # yours, so the job can write to it (launchd would create it as root)
        plist = self._plist(job)
        _bootout(self._as_admin, f"system/{job.label}")  # an older copy, if loaded
        with tempfile.TemporaryDirectory() as tmp:
            draft = Path(tmp) / plist.name
            draft.write_bytes(plistlib.dumps(spec))
            if self._as_admin(["install", "-m", "644", "-o", "root", "-g", "wheel", str(draft), str(plist)]) != 0:
                raise AutostartError("starting it at boot needs an administrator's password (sudo), which didn't work")
        code = self._as_admin(["launchctl", "bootstrap", "system", str(plist)]) if start_now else 0
        if code != 0:
            raise AutostartError(f"macOS wouldn't start it (launchctl bootstrap system: error {code})")
        return Status(True, str(plist), current=True)

    def uninstall(self, job: Job) -> Status:
        self._as_admin(["launchctl", "bootout", f"system/{job.label}"])
        self._as_admin(["rm", "-f", str(self._plist(job))])
        return Status(False, str(self._plist(job)))

    def status(self, job: Job) -> Status:
        return _plist_status(self._plist(job), self._spec(job))


def _plist_status(plist: Path, spec: dict[str, object]) -> Status:
    try:
        current = plistlib.loads(plist.read_bytes()) == spec
    except (OSError, plistlib.InvalidFileException):
        return Status(plist.exists(), str(plist))
    return Status(True, str(plist), current)


def _file_status(path: Path, content: str) -> Status:
    try:
        return Status(True, str(path), path.read_text(encoding="utf-8") == content)
    except OSError:
        return Status(path.exists(), str(path))


# ------------------------------------------------------------------ Linux
class SystemdUser:
    """~/.config/systemd/user/<name>.service, enabled with `systemctl --user`. Restarted if it crashes."""

    def __init__(self, home: Path, run: Run, *, user: str = "", at_boot: bool = False):
        self.dir = home / ".config" / "systemd" / "user"
        self.run = run
        self.user = user
        self.at_boot = at_boot  # keep running with no one logged in ("lingering"), started at boot

    def _unit(self, job: Job) -> Path:
        return self.dir / f"{job.name}.service"

    @staticmethod
    def _render(job: Job) -> str:
        env = "".join(f"Environment={shlex.quote(f'{k}={v}')}\n" for k, v in job.env.items())
        return (
            "[Unit]\n"
            f"Description=MyMind ({job.name})\n"
            "After=network-online.target\n\n"
            "[Service]\n"
            f"ExecStart={shlex.join(job.argv)}\n"
            f"{env}"
            "Restart=on-failure\n"
            "RestartSec=10\n\n"
            "[Install]\n"
            "WantedBy=default.target\n"
        )

    def install(self, job: Job) -> Status:
        self.dir.mkdir(parents=True, exist_ok=True)
        self._unit(job).write_text(self._render(job), encoding="utf-8")
        if self.at_boot and not self._linger():
            raise AutostartError("starting it at boot needs an administrator's password (sudo), which didn't work")
        self.run(["systemctl", "--user", "daemon-reload"])
        if self.run(["systemctl", "--user", "enable", f"{job.name}.service"]) != 0:
            raise AutostartError(f"systemd wouldn't enable it (systemctl --user enable {job.name})")
        if self.run(["systemctl", "--user", "restart", f"{job.name}.service"]) != 0:  # starts it, or restarts it
            raise AutostartError(f"systemd wouldn't start it: see `systemctl --user status {job.name}`")
        return Status(True, str(self._unit(job)), current=True)

    def _linger(self) -> bool:
        """Keep this user's services running with no one logged in; an administrator may have to allow it."""
        enable = ["loginctl", "enable-linger", self.user]
        return self.run(enable) == 0 or self.run(["sudo", *enable]) == 0

    def uninstall(self, job: Job) -> Status:
        self.run(["systemctl", "--user", "disable", "--now", f"{job.name}.service"])
        self._unit(job).unlink(missing_ok=True)
        self.run(["systemctl", "--user", "daemon-reload"])
        return Status(False, str(self._unit(job)))

    def status(self, job: Job) -> Status:
        return _file_status(self._unit(job), self._render(job))


class XdgAutostart:
    """~/.config/autostart/<name>.desktop: the desktop starts it at login, inside the session the tray needs."""

    def __init__(self, home: Path, spawn: Spawn):
        self.dir = Path(os.environ.get("XDG_CONFIG_HOME", home / ".config")) / "autostart"
        self.spawn = spawn

    def _entry(self, job: Job) -> Path:
        return self.dir / f"{job.name}.desktop"

    @staticmethod
    def _render(job: Job) -> str:
        env = ["env", *(f"{k}={v}" for k, v in job.env.items())] if job.env else []
        return (
            "[Desktop Entry]\n"
            "Type=Application\n"
            "Name=MyMind\n"
            "Comment=Push-to-talk memory\n"
            f"Exec={shlex.join([*env, *job.argv])}\n"
            "Terminal=false\n"
            "X-GNOME-Autostart-enabled=true\n"
        )

    def install(self, job: Job) -> Status:
        self.dir.mkdir(parents=True, exist_ok=True)
        self._entry(job).write_text(self._render(job), encoding="utf-8")
        self.spawn(job.argv, job.env)
        return Status(True, str(self._entry(job)), current=True)

    def uninstall(self, job: Job) -> Status:
        self._entry(job).unlink(missing_ok=True)
        return Status(False, str(self._entry(job)))

    def status(self, job: Job) -> Status:
        return _file_status(self._entry(job), self._render(job))


# ------------------------------------------------------------------ Windows
class Registry(Protocol):
    """The per-user Run key: HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run."""

    def get(self, name: str) -> str | None: ...
    def set(self, name: str, value: str) -> None: ...
    def delete(self, name: str) -> None: ...
    def set_env(self, name: str, value: str) -> None:
        """Set a user environment variable (HKCU\\Environment), which the Run key's programs inherit."""


RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"


class RunKey:
    """A value in the per-user Run key. Windows starts it at login; it isn't restarted if it crashes."""

    def __init__(self, registry: Registry, spawn: Spawn):
        self.registry = registry
        self.spawn = spawn

    def install(self, job: Job) -> Status:
        for k, v in job.env.items():  # the Run key has no environment of its own
            self.registry.set_env(k, v)
        self.registry.set(job.name, subprocess.list2cmdline(job.argv))
        self.spawn(job.argv, job.env)
        return Status(True, rf"HKCU\{RUN_KEY}\{job.name}", current=True)

    def uninstall(self, job: Job) -> Status:
        self.registry.delete(job.name)
        return Status(False, rf"HKCU\{RUN_KEY}\{job.name}")

    def status(self, job: Job) -> Status:
        command = self.registry.get(job.name)
        where = rf"HKCU\{RUN_KEY}\{job.name}"
        return Status(command is not None, where, command == subprocess.list2cmdline(job.argv))


if sys.platform == "win32":  # pragma: no cover - Windows only
    import winreg

    class WinRegistry:
        def get(self, name: str) -> str | None:
            try:
                with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
                    value, _ = winreg.QueryValueEx(key, name)
                    return str(value)
            except FileNotFoundError:
                return None

        def set(self, name: str, value: str) -> None:
            with winreg.CreateKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
                winreg.SetValueEx(key, name, 0, winreg.REG_SZ, value)

        def set_env(self, name: str, value: str) -> None:
            with winreg.CreateKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
                winreg.SetValueEx(key, name, 0, winreg.REG_SZ, value)

        def delete(self, name: str) -> None:
            try:
                with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
                    winreg.DeleteValue(key, name)
            except FileNotFoundError:
                pass


# ------------------------------------------------------------------ the real system
def _run(argv: Sequence[str]) -> int:  # pragma: no cover - the system's own tools
    return subprocess.run(list(argv), capture_output=True, check=False).returncode  # noqa: S603 - our own command


def _spawn(argv: Sequence[str], env: dict[str, str]) -> None:  # pragma: no cover - starts a real program
    flags = 0
    if platform.system() == "Windows":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]  # Windows only
    subprocess.Popen(  # noqa: S603 - our own command line
        list(argv),
        env={**os.environ, **env},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=platform.system() != "Windows",
        creationflags=flags,
    )


# ------------------------------------------------------------------ logging without a terminal
def log_to(path: Path, max_bytes: int = LOG_MAX_BYTES) -> IO[str]:
    """Send output and logging to `path`. A log over `max_bytes` is moved to <name>.1 first, so two at most are kept."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > max_bytes:
        path.replace(path.with_name(path.name + ".1"))
    out = path.open("a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr = out
    level = logging.getLogger().level or logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=out, force=True)
    return out


# ------------------------------------------------------------------ the `service` commands


def manage(action: str, job: Job, autostart: Autostart, what: str, when: str = "when you log in") -> int:
    """Run `mymind service <action>` (or the client's) and say what happened. `what`: "The server", "The client"."""
    if action == "install":
        try:
            s = autostart.install(job)
        except AutostartError as e:
            print(f"{what} isn't set to start: {e}", file=sys.stderr)
            return 1
        print(f"{what} now starts {when}, and is starting now.\n  {s.where}\n  log: {job.log}")
        print(f"  runs: {job.argv[0]}")
    elif action == "uninstall":
        s = autostart.uninstall(job)
        print(f"{what} no longer starts {when}.\n  removed {s.where}")
    else:
        s = autostart.status(job)
        print(f"{what} starts {when}: {'yes' if s.installed else 'no'}\n  {s.where}\n  log: {job.log}")
    return 0
