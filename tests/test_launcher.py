"""Launchers for push-to-talk, with MyMind's icon: what each system is left with, through fakes of its own tools."""

import base64
import os
import plistlib
import re
import shlex
from pathlib import Path

import pytest
from PIL import Image

from mymind.autostart import Job
from mymind.client.launcher import DesktopEntry, MacApp, StartMenuShortcut, app_icon

TRAY = Job(
    "mymind-client",
    ["/opt/py/bin/python", "-m", "mymind.client.cli", "run", "--log", "/c/client.log"],
    Path("/c/client.log"),
    gui=True,
    env={"MYMIND_CLIENT_DIR": "/c d"},
)


def test_the_app_icon_is_drawn_at_any_size():
    for size in (16, 256, 1024):
        assert app_icon(size).size == (size, size)


# ------------------------------------------------------------------ macOS
def test_a_mac_app_starts_push_to_talk_from_applications(tmp_path):
    where = MacApp(tmp_path).install(TRAY)
    assert where == tmp_path / "Applications/MyMind.app"
    info = plistlib.loads((where / "Contents/Info.plist").read_bytes())
    assert info["CFBundleName"] == "MyMind"
    assert info["LSUIElement"] is True  # a menu-bar app: no Dock icon
    assert info["NSMicrophoneUsageDescription"]  # macOS asks with this when it first listens
    program = where / "Contents/MacOS" / info["CFBundleExecutable"]
    assert os.access(program, os.X_OK)
    script = program.read_text()
    assert f"exec {shlex.join(TRAY.argv)}" in script
    assert "export MYMIND_CLIENT_DIR='/c d'" in script
    icon = where / "Contents/Resources" / f"{info['CFBundleIconFile']}.icns"
    assert Image.open(icon).format == "ICNS"


def test_installing_the_mac_app_again_replaces_it(tmp_path):
    mac = MacApp(tmp_path)
    mac.install(TRAY)
    (tmp_path / "Applications/MyMind.app/Contents/stale").write_text("old")
    mac.install(Job(TRAY.name, [*TRAY.argv, "--mode", "hold"], TRAY.log, gui=True))
    assert not (tmp_path / "Applications/MyMind.app/Contents/stale").exists()
    assert "--mode hold" in (tmp_path / "Applications/MyMind.app/Contents/MacOS/MyMind").read_text()


def test_removing_the_mac_app(tmp_path):
    mac = MacApp(tmp_path)
    mac.install(TRAY)
    assert mac.installed()
    mac.uninstall()
    assert not mac.installed()
    assert not (tmp_path / "Applications/MyMind.app").exists()


# ------------------------------------------------------------------ Linux
def test_a_desktop_entry_lists_push_to_talk_with_the_apps(tmp_path):
    linux = DesktopEntry(tmp_path)
    where = linux.install(TRAY)
    assert where == tmp_path / ".local/share/applications/mymind.desktop"
    entry = dict(line.split("=", 1) for line in where.read_text().splitlines() if "=" in line)
    assert entry["Name"] == "MyMind"
    assert entry["Exec"] == shlex.join(["env", "MYMIND_CLIENT_DIR=/c d", *TRAY.argv])
    assert Image.open(entry["Icon"]).format == "PNG"
    linux.uninstall()
    assert not linux.installed()


# ------------------------------------------------------------------ Windows
class WScriptShell:
    """PowerShell as far as making a shortcut goes: the shortcuts it leaves, with their fields."""

    LITERAL = r"'((?:[^']|'')*)'"

    def __init__(self):
        self.shortcuts = {}

    def __call__(self, argv):
        assert argv[:4] == ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand"]
        script = base64.b64decode(argv[4]).decode("utf-16-le")

        def value(before):
            return re.search(re.escape(before) + self.LITERAL, script)[1].replace("''", "'")

        lnk = value("CreateShortcut(")
        self.shortcuts[lnk] = {
            "target": value("TargetPath = "),
            "arguments": value("Arguments = "),
            "icon": value("IconLocation = "),
        }
        Path(lnk).write_text("shortcut")
        return 0


def test_a_start_menu_shortcut_starts_push_to_talk(tmp_path):
    shell = WScriptShell()
    windows = StartMenuShortcut(tmp_path / "AppData/Roaming", tmp_path / "client", shell)
    where = windows.install(TRAY)
    assert where == tmp_path / "AppData/Roaming/Microsoft/Windows/Start Menu/Programs/MyMind.lnk"
    assert windows.installed()
    made = shell.shortcuts[str(where)]
    assert made["target"] == TRAY.argv[0]
    assert made["arguments"] == "-m mymind.client.cli run --log /c/client.log"
    assert Image.open(made["icon"]).format == "ICO"
    windows.uninstall()
    assert not windows.installed()


def test_a_shortcut_keeps_spaces_and_quotes_in_its_paths(tmp_path):
    shell = WScriptShell()
    home = tmp_path / "O'Neil Smith"
    tray = Job("mymind-client", [str(home / "My Python/pythonw.exe"), "run", "--log", str(home / "a log.txt")], home)
    windows = StartMenuShortcut(home / "AppData/Roaming", home / "client", shell)
    made = shell.shortcuts[str(windows.install(tray))]
    assert made["target"] == tray.argv[0]
    assert made["arguments"] == f'run --log "{home / "a log.txt"}"'


def test_a_shortcut_powershell_didnt_make_is_reported(tmp_path):
    from mymind.autostart import AutostartError

    windows = StartMenuShortcut(tmp_path, tmp_path / "client", lambda argv: 0)
    with pytest.raises(AutostartError):
        windows.install(TRAY)


def test_a_shortcut_windows_wont_make_is_reported(tmp_path):
    from mymind.autostart import AutostartError

    windows = StartMenuShortcut(tmp_path, tmp_path / "client", lambda argv: 1)
    with pytest.raises(AutostartError):
        windows.install(TRAY)


def test_mymind_client_launcher_makes_and_removes_it(tmp_path, monkeypatch, capsys):
    import argparse

    from mymind.client.cli import cmd_launcher

    monkeypatch.setenv("MYMIND_CLIENT_DIR", str(tmp_path / "client"))
    mac = MacApp(tmp_path)
    assert cmd_launcher(argparse.Namespace(action="install"), mac) == 0
    assert mac.installed()
    assert "MyMind.app" in capsys.readouterr().out
    assert cmd_launcher(argparse.Namespace(action="uninstall"), mac) == 0
    assert not mac.installed()
