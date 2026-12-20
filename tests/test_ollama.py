"""Whether Ollama starts at boot on a Mac, and setting it to: what launchd is left with."""

import plistlib

import pytest

from conftest import Launchd
from mymind.ollama import BootStart, OllamaOnMac

OLLAMA = "/opt/homebrew/bin/ollama"


@pytest.fixture
def mac(tmp_path):
    (tmp_path / "LaunchDaemons").mkdir()
    (tmp_path / "home/Library/LaunchAgents").mkdir(parents=True)
    launchd = Launchd(gui_session=False)
    ollama = OllamaOnMac(
        OLLAMA, "annie", tmp_path / "home", tmp_path / "state", launchd, daemons=tmp_path / "LaunchDaemons"
    )
    return ollama, launchd, tmp_path


def plist(folder, name, *argv, env=None):
    spec = {"Label": name, "ProgramArguments": list(argv), "EnvironmentVariables": env or {}}
    (folder / name).write_bytes(plistlib.dumps(spec))


def test_ollama_set_to_start_at_boot_runs_as_you_with_your_models(mac):
    ollama, launchd, tmp_path = mac
    assert ollama.at_boot() is None
    ollama.set_at_boot(start_now=True)
    assert ollama.at_boot() == BootStart(str(tmp_path / "LaunchDaemons/net.mymind.ollama.plist"), 11434)
    running = launchd.loaded["net.mymind.ollama"]
    assert running["ProgramArguments"] == [OLLAMA, "serve"]
    assert running["UserName"] == "annie"
    assert running["EnvironmentVariables"]["HOME"] == str(tmp_path / "home")  # so ~/.ollama: the models you have


def test_ollama_set_up_while_another_is_running_takes_over_at_the_next_restart(mac):
    ollama, launchd, _ = mac
    ollama.set_at_boot(start_now=False)
    assert ollama.at_boot() is not None  # launchd loads it at boot
    assert "net.mymind.ollama" not in launchd.loaded  # not now: the running one has the port


@pytest.mark.parametrize(
    ("host", "port"),
    [(None, 11434), ("0.0.0.0:13579", 13579), ("127.0.0.1", 11434), ("http://localhost:9000", 9000), (":7000", 7000)],
)
def test_ollama_started_at_boot_by_something_else_is_seen_with_its_port(mac, host, port):
    ollama, _, tmp_path = mac
    daemons = tmp_path / "LaunchDaemons"
    plist(
        daemons, "com.example.ollama.plist", "/usr/local/bin/ollama", "serve", env={"OLLAMA_HOST": host} if host else {}
    )
    plist(daemons, "com.example.other.plist", "/usr/bin/true")
    assert ollama.at_boot() == BootStart(str(daemons / "com.example.ollama.plist"), port)


@pytest.mark.parametrize("name", ["homebrew.mxcl.ollama.plist", "sh.brew.ollama.plist"])
def test_ollama_started_at_login_by_homebrew_is_seen_with_how_to_stop_it(mac, name):
    ollama, _, tmp_path = mac
    assert ollama.at_login() is None
    plist(tmp_path / "home/Library/LaunchAgents", name, "/opt/homebrew/opt/ollama/bin/ollama", "serve")
    assert "brew services stop ollama" in ollama.at_login()


def test_a_plist_that_cant_be_read_is_skipped(mac):
    ollama, _, tmp_path = mac
    (tmp_path / "LaunchDaemons" / "broken.plist").write_text("not a plist")
    assert ollama.at_boot() is None
