"""`mymind uninstall`: what's left on the computer afterwards. Your notes always are."""

import argparse

import pytest

from conftest import Console, Remembers, Shortcut, Tray, push_to_talk
from mymind.cli import cmd_uninstall
from mymind.client.here import tray_job
from mymind.config import Config
from mymind.local import server_job
from mymind.uninstall import Parts


class Computer:
    """MyMind set up on a computer: its starts, tray, launcher, folders, and whether its program is there."""

    def __init__(self, tmp_path, *, at_boot=False, vault=None):
        self.state, self.client_dir = tmp_path / "state", tmp_path / "client"
        self.vault = vault or tmp_path / "Notes"
        Config(self.state, self.vault).write_default()
        self.vault.mkdir(parents=True, exist_ok=True)
        (self.vault / "note.md").write_text("Sam recommended Piranesi.")
        self.client_dir.mkdir()
        (self.client_dir / "client.toml").write_text("")
        self.login, self.boot, self.tray = Remembers(), Remembers(), Tray()
        (self.boot if at_boot else self.login).install(server_job(self.state))
        self.tray.install(tray_job())
        self.launcher = Shortcut()
        self.launcher.install(tray_job())
        self.program, self.paired = True, True
        self.ollama_at_boot = tmp_path / "net.mymind.ollama.plist"

    def parts(self, console):
        def remove_program():
            self.program = False
            return "MyMind is uninstalled."

        return Parts(
            console=console,
            server_starts=lambda at_boot: self.boot if at_boot else self.login,
            push_to_talk=push_to_talk(self.tray, self.launcher),
            remove_program=remove_program,
            forget_pairing=lambda: setattr(self, "paired", False),
            ollama_at_boot=self.ollama_at_boot,
        )

    def uninstall(self, *answers, yes=False):
        console = Console(*answers)
        args = argparse.Namespace(state=self.state, yes=yes)
        return cmd_uninstall(args, self.parts(console)), console


@pytest.fixture
def computer(tmp_path, monkeypatch):
    monkeypatch.setenv("MYMIND_CLIENT_DIR", str(tmp_path / "client"))
    return Computer(tmp_path)


def test_it_asks_first_and_changes_nothing_unless_you_say_yes(computer):
    code, console = computer.uninstall("")
    assert code == 1
    assert "Nothing was changed" in console.text
    assert computer.login.jobs
    assert computer.tray.jobs
    assert computer.program


def test_it_stops_everything_and_removes_the_program_but_keeps_your_notes(computer):
    code, console = computer.uninstall("y")
    assert code == 0
    assert computer.login.jobs == {}
    assert computer.tray.jobs == {}
    assert not computer.tray.is_running
    assert not computer.launcher.installed()
    assert not computer.program
    assert (computer.vault / "note.md").read_text() == "Sam recommended Piranesi."
    assert str(computer.vault) in console.text


def test_settings_are_kept_unless_you_ask(computer):
    computer.uninstall("y")
    assert (computer.state / "config.toml").exists()
    assert (computer.client_dir / "client.toml").exists()
    assert computer.paired


def test_settings_can_go_too(computer):
    computer.uninstall("y", "y")
    assert not computer.state.exists()
    assert not computer.client_dir.exists()
    assert not computer.paired  # the token in the keychain too
    assert (computer.vault / "note.md").exists()


def test_notes_kept_inside_the_settings_folder_keep_it(tmp_path, monkeypatch):
    monkeypatch.setenv("MYMIND_CLIENT_DIR", str(tmp_path / "client"))
    computer = Computer(tmp_path, vault=tmp_path / "state/vault")
    computer.uninstall("y", "y")
    assert (computer.vault / "note.md").exists()


def test_a_server_that_starts_at_boot_stops_starting(tmp_path, monkeypatch):
    monkeypatch.setenv("MYMIND_CLIENT_DIR", str(tmp_path / "client"))
    computer = Computer(tmp_path, at_boot=True)
    computer.uninstall(yes=True)
    assert computer.boot.jobs == {}
    assert not computer.program


def test_ollama_set_to_start_at_boot_is_left_and_said(computer):
    computer.ollama_at_boot.write_text("plist")
    _code, console = computer.uninstall("y")
    assert computer.ollama_at_boot.exists()
    assert str(computer.ollama_at_boot) in console.text
