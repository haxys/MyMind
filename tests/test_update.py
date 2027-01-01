"""`mymind update` and `mymind restart`: what uv is asked to install, and what runs afterwards."""

import argparse
import sys
from pathlib import Path

import pytest

from conftest import Remembers, Tray, push_to_talk
from mymind.cli import cmd_update
from mymind.client.here import tray_job
from mymind.local import server_job
from mymind.update import Installed, Update, installed_by_uv, restart_here, source_url, stream

RECEIPT = """\
[tool]
requirements = [{{ name = "mymind", extras = ["server", "client"], directory = "/src/MyMind" }}]
python = "3.13"
entrypoints = [
    {{ name = "mymind", install-path = "{bin}/mymind.exe", from = "mymind" }},
    {{ name = "mymind-client", install-path = "{bin}/mymind-client.exe", from = "mymind" }},
]
"""


@pytest.fixture
def installed(tmp_path):
    prefix, bin_ = tmp_path / "tools/mymind", tmp_path / "bin"
    prefix.mkdir(parents=True)
    (prefix / "uv-receipt.toml").write_text(RECEIPT.format(bin=bin_.as_posix()))
    found = Installed.at(prefix)
    for program in found.launchers:
        program.parent.mkdir(parents=True, exist_ok=True)
        program.write_text("the last copy")
    return found


class Uv:
    """uv, as far as updating goes: the commands it was given, the programs there when it ran, and the programs it
    writes. `tool upgrade` writes only the environment's own copies (in Scripts, on Windows): the ones on the PATH
    it takes to be there already. `tool install --force` writes them all."""

    def __init__(self, installed, code=0):
        self.installed, self.code = installed, code
        self.commands, self.saw = [], []

    def __call__(self, argv):
        self.commands.append(list(argv))
        self.saw = [p for p in self.installed.launchers if p.exists()]
        if self.code == 0:
            upgrade = argv[1:3] == ["tool", "upgrade"]
            for p in self.installed.launchers:
                if not upgrade or p.parent.name == "Scripts":
                    p.write_text("the new copy")
        return self.code


class Restarts:
    def __init__(self):
        self.count = 0

    def __call__(self):
        self.count += 1
        return 0


def test_a_copy_uv_installed_knows_its_extras_and_programs(installed, tmp_path):
    assert installed.extras == ["server", "client"]
    assert tmp_path / "bin/mymind.exe" in installed.launchers


def test_a_copy_uv_installed_is_told_from_one_run_from_source(installed, tmp_path):
    assert installed_by_uv(tmp_path / "tools/mymind")
    assert not installed_by_uv(tmp_path)


def test_a_copy_run_from_its_source_folder_says_how_to_update_it(capsys):
    assert cmd_update(argparse.Namespace(state=Path("unused"), source=None)) == 1  # (this test run is one)
    assert "git pull" in capsys.readouterr().err


def test_an_update_installs_again_from_where_it_came_from_then_restarts(installed):
    uv, restarts, said = Uv(installed), Restarts(), []
    assert Update("uv", installed, uv, restarts, say=said.append)() == 0
    assert "reinstalled" in said[-1]
    assert uv.commands == [["uv", "tool", "upgrade", "mymind", "--reinstall-package", "mymind"]]
    assert restarts.count == 1


def test_what_uv_says_is_shown_except_that_there_was_nothing_to_upgrade(capfd):
    """uv says that of the packages MyMind uses, right after reinstalling MyMind."""
    uv = "import sys; sys.stderr.write('Built mymind\\nNothing to upgrade\\nerror: no network\\n'); sys.exit(2)"
    assert stream([sys.executable, "-c", uv]) == 2
    assert capfd.readouterr().err.splitlines() == ["Built mymind", "error: no network"]


@pytest.mark.parametrize(
    ("source", "url"),
    [
        ("https://github.com/someone/MyMind@dev", "git+https://github.com/someone/MyMind@dev"),
        ("git+ssh://git@github.com/someone/MyMind", "git+ssh://git@github.com/someone/MyMind"),
    ],
)
def test_an_update_can_come_from_somewhere_else_with_the_same_extras(installed, source, url):
    uv = Uv(installed)
    Update("uv", installed, uv, Restarts())(source)
    assert uv.commands[0][:3] == ["uv", "tool", "install"]
    assert uv.commands[0][-1] == f"mymind[server,client] @ {url}"


def test_a_folder_is_installed_from_by_its_full_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert source_url("My Copy") == (tmp_path / "My Copy").as_uri()


def test_an_update_that_fails_changes_nothing(installed):
    restarts = Restarts()
    assert Update("uv", installed, Uv(installed, code=2), restarts)() == 2
    assert restarts.count == 0  # the copy that runs is still the one installed


def test_on_windows_what_runs_is_stopped_and_the_programs_set_aside_first(installed):
    uv, restarts, stopped = Uv(installed), Restarts(), []
    Update("uv", installed, uv, restarts, windows=True, stop=lambda: stopped.append(True))()
    assert stopped
    assert uv.saw == []  # uv could write every program: none was in its way
    assert restarts.count == 1


def test_on_windows_the_programs_are_all_there_after_an_update(installed):
    Update("uv", installed, Uv(installed), Restarts(), windows=True)()
    assert all(p.exists() for p in installed.launchers)  # `mymind` still runs from a new terminal


def test_on_windows_installing_from_elsewhere_waits_until_mymind_has_exited(installed):
    """uv makes the whole environment again for that, this Python with it, which Windows won't delete while it runs."""
    uv, restarts, handed = Uv(installed), Restarts(), []
    code = Update("uv", installed, uv, restarts, windows=True, hand_off=handed.append)(
        "https://github.com/someone/MyMind"
    )
    assert code == 0
    assert uv.commands == []  # not from here
    assert handed[0][-1] == "mymind[server,client] @ git+https://github.com/someone/MyMind"
    assert all(p.read_text() == "the last copy" for p in installed.launchers)  # untouched until then


def test_on_windows_a_failed_update_puts_the_programs_back_and_restarts_what_was_stopped(installed):
    restarts = Restarts()
    Update("uv", installed, Uv(installed, code=1), restarts, windows=True)()
    assert all(p.read_text() == "the last copy" for p in installed.launchers)
    assert restarts.count == 1


# ------------------------------------------------------------------ restarting
def set_up(state, starts, *, server=True, client=True):
    if server:
        (state / "config.toml").write_text("")
        starts.install(server_job(state))
    if client:
        starts.install(tray_job())
    return starts


@pytest.mark.parametrize("at_boot", [False, True])
def test_restarting_starts_the_server_again_the_way_its_set_up(tmp_path, at_boot):
    login, boot = Remembers(), Remembers()
    set_up(tmp_path, boot if at_boot else login, client=False)
    assert restart_here(tmp_path, lambda b: boot if b else login, push_to_talk(), say=lambda _: None) == 0
    assert (boot if at_boot else login).starts["mymind-server"] == 2
    assert "mymind-server" not in (login if at_boot else boot).jobs  # not set up the other way too


def test_restarting_quits_the_running_tray_and_starts_it_again(tmp_path):
    tray = set_up(tmp_path, Tray(), server=False)
    restart_here(tmp_path, lambda _b: Remembers(), push_to_talk(tray), say=lambda _: None)
    assert tray.quits == 1  # asked to quit first: a second tray would quit at once
    assert tray.is_running
    assert tray.starts["mymind-client"] == 2


def test_restarting_leaves_alone_what_isnt_set_up_here(tmp_path):
    login, tray = Remembers(), Tray(running=True)  # (run by hand, not set to start)
    assert restart_here(tmp_path, lambda _b: login, push_to_talk(tray), say=lambda _: None) == 0
    assert login.jobs == {}
    assert tray.jobs == {}
