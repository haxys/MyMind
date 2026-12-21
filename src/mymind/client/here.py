"""Push-to-talk on this computer: its start at login, its launcher with the other apps, and the tray that runs.

Setting up, updating and uninstalling all change these together, so they're kept in step here."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol

from .config import config_dir

if TYPE_CHECKING:
    from pathlib import Path

    from ..autostart import Autostart, Job
    from .launcher import Launcher

TRAY_START_S = 15  # for a tray just started to answer
TRAY_QUIT_S = 10  # for a tray asked to quit to go


def tray_job() -> Job:
    """The tray client, as it's started at login (and by the launcher)."""
    from .. import autostart as auto

    return auto.job("mymind-client", ["run"], config_dir() / "client.log", gui=True)


class TrayControl(Protocol):
    """The tray running for this user, if any."""

    def running(self) -> bool: ...
    def quit(self) -> None: ...
    def shortcut_problem(self) -> str: ...


def _within(seconds: float, done: Callable[[], bool]) -> bool:
    deadline = time.monotonic() + seconds
    while not done():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.2)
    return True


class PushToTalk:
    def __init__(self, starts: Autostart, launcher: Launcher, tray: TrayControl, *, start_s: float = TRAY_START_S):
        self.starts = starts
        self.launcher = launcher
        self.tray = tray
        self.start_s = start_s  # how long a tray just started may take to answer

    @classmethod
    def here(cls) -> PushToTalk:  # pragma: no cover - this computer's own
        from ..autostart import for_this_system
        from .config import ClientConfig
        from .control import RunningTray
        from .launcher import for_this_system as launcher

        return cls(for_this_system(gui=True), launcher(), RunningTray(ClientConfig.load()))

    @property
    def job(self) -> Job:
        return tray_job()

    def set_up(self) -> bool:
        """Start at login, and now unless it runs already as set up (a second tray would see the first and quit).
        Whether it's running."""
        job = self.job
        running = self.tray.running()
        if not running or not self.starts.status(job).current:  # (or another copy of MyMind runs)
            self.starts.install(job)
        return running or _within(self.start_s, self.tray.running)

    def shortcut_problem(self) -> str:
        """What stops the running tray's shortcut working (macOS: no permission yet), or ""."""
        return self.tray.shortcut_problem()

    def add_launcher(self) -> Path:
        """With the other apps, to start it again after quitting it. Raises AutostartError if the system won't."""
        return self.launcher.install(self.job)

    def restart(self) -> bool:
        """Start it again the way it's set up, so it runs the MyMind installed now. False if it isn't set up here."""
        job = self.job
        if not self.starts.status(job).installed:
            return False
        if self.tray.running():
            self.tray.quit()
            _within(TRAY_QUIT_S, lambda: not self.tray.running())
        self.starts.install(job)
        return True

    def remove(self) -> list[str]:
        """No start at login, no launcher, and no tray running. What was removed, said."""
        done = []
        job = self.job
        if self.starts.status(job).installed:
            self.starts.uninstall(job)
            done.append("Push-to-talk no longer starts when you log in.")
        if self.tray.running():
            self.tray.quit()
        if self.launcher.installed():
            done.append(f"Removed {self.launcher.uninstall()}")
        return done
