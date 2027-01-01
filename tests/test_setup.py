"""`mymind setup`: one guided command that leaves MyMind running, set up for how it will be used."""

import argparse
import socket
import sys
import tomllib

import pytest

from conftest import Console, Remembers, Shortcut, Tray, push_to_talk
from mymind.autostart import AutostartError
from mymind.cli import cmd_setup
from mymind.client.pairing import Paired
from mymind.config import Config, LlmConfig, memory_gb, suggested_llm
from mymind.local import THIS_COMPUTER_ONLY, server_answers
from mymind.net import ALL_INTERFACES, network_name
from mymind.ollama import BootStart
from mymind.setup import Parts, Setup
from mymind.speech.extras import install_command, suggested_stt

BACKENDS = {"pywhispercpp": "whispercpp", "mlx_whisper": "mlx", "faster_whisper": "faster-whisper"}
LLM, EMBED = LlmConfig().model, "nomic-embed-text"


class Ollama:
    """How Ollama starts on this computer."""

    def __init__(self, *, at_boot=None, at_login=None, serves=None):
        self.boot, self.login, self.set_now = at_boot, at_login, []
        self.serves = serves  # the model server it is, which runs once it's started

    def at_boot(self):
        return self.boot

    def at_login(self):
        return self.login

    def set_at_boot(self, start_now):
        self.boot = BootStart("net.mymind.ollama.plist", 11434)
        self.set_now.append(start_now)
        if start_now and self.serves is not None:
            self.serves.running = True


class ModelServer:
    def __init__(self, have=(), *, running=True, can_pull=True, offline=False):
        self.have, self.running, self.pullable, self.offline = set(have), running, can_pull, offline

    def models(self):
        return set(self.have) if self.running else None

    def can_pull(self):
        return self.pullable

    def pull(self, name):
        if self.offline:
            return False
        self.have.add(f"{name}:latest" if ":" not in name else name)
        return True


@pytest.fixture
def client_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("MYMIND_CLIENT_DIR", str(tmp_path / "client"))
    return tmp_path / "client"


@pytest.fixture
def state(tmp_path, client_dir):
    return tmp_path / "state"


@pytest.fixture
def vault(tmp_path):
    return tmp_path / "Notes"


def run(
    state,
    console,
    *,
    models=None,
    installed=("pywhispercpp",),
    server=True,
    pairs=True,
    starts=None,
    paired=False,
    answers=True,
    remote=False,
    ollama=None,
    launcher=None,
):
    starts = starts or {"server": Remembers(), "boot": Remembers(), "client": Tray()}
    pairing = Paired("https://127.0.0.1:8443", "this computer", "t", "pem")
    pair_here = (lambda _state: pytest.fail("paired again")) if paired else (lambda _state: pairing if pairs else None)
    parts = Parts(
        console=console,
        server_autostart=lambda at_boot: starts["boot" if at_boot else "server"],
        models=lambda url: (
            models.get(url, ModelServer(running=False))
            if isinstance(models, dict)
            else models
            if models is not None
            else ModelServer({f"{LLM}", f"{EMBED}:latest"})
        ),
        installed=lambda module: module in installed,
        can_run_server=lambda: server,
        pair_here=pair_here,
        paired=lambda: paired,
        server_answers=answers if callable(answers) else lambda _cfg, _wait_s: answers,
        remote=lambda: remote,
        ollama=lambda _state: ollama,
        push_to_talk=push_to_talk(starts["client"], launcher),
    )
    code = Setup(parts).run(state)
    return code, {**starts["server"].jobs, **starts["boot"].jobs}, starts["client"].jobs


def settings(state):
    return tomllib.loads((state / "config.toml").read_text())


def test_by_default_everything_runs_on_this_computer_and_starts_at_login(state, vault):
    console = Console("", str(vault))  # the default use; where the notes go
    code, server, client = run(state, console)
    assert code == 0
    assert settings(state)["host"] == THIS_COMPUTER_ONLY  # not reachable from the network
    assert settings(state)["vault"] == vault.as_posix()
    assert vault.is_dir()
    assert "mymind-server" in server
    assert "mymind-client" in client
    assert "paired" in console.text.lower()
    assert "https://localhost:8443" in console.text


def test_shared_with_other_devices_the_server_listens_on_the_network(state, vault):
    console = Console("2", str(vault))
    run(state, console)
    assert settings(state)["host"] == ALL_INTERFACES
    assert "mymind pair" in console.text  # how to add the others


def test_a_server_for_other_computers_has_no_push_to_talk_here(state, vault):
    console = Console("3", str(vault))
    _, server, client = run(state, console)
    assert settings(state)["host"] == ALL_INTERFACES
    assert "mymind-server" in server
    assert client == {}


def test_over_ssh_it_suggests_a_server_only_as_there_is_no_screen_for_a_tray(state, vault):
    console = Console("", str(vault))  # the default
    _, server, client = run(state, console, remote=True)
    assert "mymind-server" in server
    assert client == {}
    assert "ssh" in console.text.lower()  # says why


def test_paired_with_a_server_elsewhere_it_suggests_talking_to_that_one(state):
    console = Console("")  # the default
    _, server, client = run(state, console, paired=True)  # no server set up here
    assert server == {}
    assert not (state / "config.toml").exists()
    assert "mymind-client" in client


def test_choosing_server_only_later_removes_push_to_talk_here(state, vault):
    starts = {"server": Remembers(), "boot": Remembers(), "client": Tray()}
    run(state, Console("", str(vault)), starts=starts)
    run(state, Console("3"), starts=starts, paired=True)
    assert starts["client"].jobs == {}
    assert "mymind-server" in starts["boot"].jobs
    assert starts["server"].jobs == {}  # not also at login, where it would find its port taken


def started_at(state, vault, *answers, remote=False):
    starts = {"server": Remembers(), "boot": Remembers(), "client": Tray()}
    run(state, Console(*answers), starts=starts, remote=remote)
    return {when for when in ("server", "boot") if "mymind-server" in starts[when].jobs}


def test_on_one_computer_the_server_starts_when_you_log_in(state, vault):
    assert started_at(state, vault, "", str(vault)) == {"server"}


def test_a_server_only_starts_at_boot_with_no_one_logged_in(state, vault):
    assert started_at(state, vault, "3", str(vault)) == {"boot"}


def test_set_up_over_ssh_the_server_starts_at_boot_whatever_the_use(state, vault):
    assert started_at(state, vault, "2", str(vault), remote=True) == {"boot"}


class Refuses(Remembers):
    def install(self, j):
        raise AutostartError("starting it at boot needs an administrator's password (sudo), which didn't work")


def test_a_server_the_system_wont_start_says_why_and_doesnt_wait_for_it(state, vault):
    console = Console("3", str(vault))
    starts = {"server": Remembers(), "boot": Refuses(), "client": Tray()}
    assert run(state, console, starts=starts, answers=False)[0] == 1
    assert "administrator's password" in console.text
    assert "Waiting for the server" not in console.text
    assert "MyMind is set up" not in console.text


def test_a_server_at_boot_starts_ollama_at_boot_too_then_checks_the_models_on_it(state, vault):
    models = ModelServer(running=False)
    ollama = Ollama(serves=models)
    console = Console("3", str(vault))  # and yes to downloading
    run(state, console, models=models, ollama=ollama)
    assert ollama.at_boot() is not None
    assert ollama.set_now == [True]  # none running: started now
    assert models.models() >= {LLM, f"{EMBED}:latest"}  # offered once it ran
    assert "not running" not in console.text


def test_ollama_already_starting_at_boot_is_left_as_it_is(state, vault):
    ollama = Ollama(at_boot=BootStart("com.example.ollama.plist", 11434))
    console = Console("3", str(vault))
    run(state, console, ollama=ollama)
    assert ollama.set_now == []
    assert "Ollama starts when this computer starts" in console.text


ANOTHER_OLLAMA = "http://localhost:13579/v1"


def test_an_ollama_started_at_boot_on_another_port_is_offered_and_used(state, vault):
    ollama = Ollama(at_boot=BootStart("com.example.ollama.plist", 13579))
    console = Console("3", str(vault), "")  # yes to using it
    run(state, console, models={ANOTHER_OLLAMA: ModelServer({LLM, EMBED})}, ollama=ollama)
    assert settings(state)["llm"]["base_url"] == ANOTHER_OLLAMA
    assert settings(state)["embedding"]["base_url"] == ANOTHER_OLLAMA
    assert ollama.set_now == []  # no second Ollama
    assert "Models ready" in console.text  # checked on that one


def test_switching_to_another_ollama_restarts_the_server_to_use_it(state, vault):
    starts = {"server": Remembers(), "boot": Remembers(), "client": Tray()}
    run(state, Console("3", str(vault)), starts=starts)
    ollama = Ollama(at_boot=BootStart("com.example.ollama.plist", 13579))
    run(state, Console("3", ""), starts=starts, models={ANOTHER_OLLAMA: ModelServer({LLM, EMBED})}, ollama=ollama)
    assert starts["boot"].starts["mymind-server"] == 2  # it reads its settings when it starts


def test_switching_speech_package_restarts_the_server(state, vault):
    starts = {"server": Remembers(), "boot": Remembers(), "client": Tray()}
    run(state, Console("", str(vault)), starts=starts, installed=("pywhispercpp",))
    run(state, Console(), starts=starts, installed=("mlx_whisper",), paired=True)
    assert starts["server"].starts["mymind-server"] == 2


def test_running_it_again_with_nothing_changed_leaves_the_server_running(state, vault):
    starts = {"server": Remembers(), "boot": Remembers(), "client": Tray()}
    run(state, Console("", str(vault)), starts=starts)
    run(state, Console(), starts=starts, paired=True)
    assert starts["server"].starts["mymind-server"] == 1


def test_an_ollama_on_another_port_refused_starts_no_second_one(state, vault):
    ollama = Ollama(at_boot=BootStart("com.example.ollama.plist", 13579))
    console = Console("3", str(vault), "n")
    run(state, console, models={ANOTHER_OLLAMA: ModelServer({LLM, EMBED})}, ollama=ollama)
    assert settings(state)["llm"]["base_url"] == "http://localhost:11434/v1"
    assert ollama.set_now == []
    assert "base_url" in console.text  # how to change it later


def test_an_ollama_set_to_start_at_boot_that_isnt_answering_is_said_once(state, vault):
    ollama = Ollama(at_boot=BootStart("com.example.ollama.plist", 11434))
    console = Console("3", str(vault))
    run(state, console, models=ModelServer(running=False), ollama=ollama)
    assert "com.example.ollama.plist" in console.text
    assert "isn't answering" in console.text
    assert "run `mymind setup` again" not in console.text  # not a second, different story


def test_an_ollama_running_now_is_taken_over_at_the_next_restart(state, vault):
    ollama = Ollama()
    console = Console("3", str(vault))
    run(state, console, ollama=ollama)  # the model server is answering
    assert ollama.set_now == [False]
    assert "next restart" in console.text


def test_ollama_started_at_login_by_something_else_is_pointed_out(state, vault):
    console = Console("3", str(vault))
    run(state, console, ollama=Ollama(at_login="Homebrew starts Ollama when you log in (brew services stop ollama)"))
    assert "brew services stop ollama" in console.text


def test_on_one_computer_ollama_is_left_to_start_as_it_does(state, vault):
    ollama = Ollama()
    run(state, Console("", str(vault)), ollama=ollama)
    assert ollama.set_now == []


def test_where_other_devices_find_the_server(state, vault):
    console = Console("2", str(vault))
    run(state, console)
    assert f"https://{network_name()}.local:8443" in console.text
    alone = Console("", str(vault))
    run(state.with_name("alone"), alone)
    assert "https://localhost:8443" in alone.text
    assert ".local:8443" not in alone.text


def test_push_to_talk_gets_a_launcher_with_the_other_apps(state, vault):
    launcher = Shortcut()
    console = Console("", str(vault))
    _, _, client = run(state, console, launcher=launcher)
    assert launcher.job.argv == client["mymind-client"].argv  # the same tray as at login
    assert "MyMind.app" in console.text


def test_a_server_only_quits_the_tray_that_ran_here(state, vault):
    starts = {"server": Remembers(), "boot": Remembers(), "client": Tray()}
    run(state, Console("", str(vault)), starts=starts)
    run(state, Console("3"), starts=starts, paired=True)
    assert not starts["client"].is_running
    assert starts["client"].jobs == {}


def test_a_server_only_has_no_launcher(state, vault):
    launcher = Shortcut()
    run(state, Console("", str(vault)), launcher=launcher)
    run(state, Console("3"), launcher=launcher, paired=True)
    assert not launcher.installed()


def test_a_client_of_a_server_elsewhere_pairs_from_the_tray(state):
    console = Console("4")
    _, server, client = run(state, console)
    assert not (state / "config.toml").exists()
    assert server == {}
    assert "mymind-client" in client
    assert "pairing page" in console.text


def test_a_copy_without_the_server_is_set_up_as_a_client_without_asking(state):
    console = Console()
    _, server, client = run(state, console, server=False)
    assert server == {}
    assert "mymind-client" in client
    assert console.lines[0] != console.lines[-1]  # it said something...
    assert not any("1)" in line for line in console.lines)  # ...but asked nothing about how it's used


def test_if_pairing_here_fails_the_tray_offers_it_when_it_starts(state, vault):
    console = Console("", str(vault))
    _, _, client = run(state, console, pairs=False)
    assert "mymind-client" in client
    assert "pairing page" in console.text


def test_a_server_that_doesnt_answer_points_to_its_log(state, vault):
    console = Console("", str(vault))
    run(state, console, answers=False, pairs=False)
    assert "waiting for the server" in console.text.lower()
    assert str(state / "logs" / "server.log") in console.text
    assert "server starts when you log in, and is running now" not in console.text  # it isn't


def test_running_it_again_keeps_your_settings(state, vault, tmp_path):
    run(state, Console("", str(vault)))
    console = Console("", str(tmp_path / "elsewhere"))
    run(state, console)
    assert settings(state)["vault"] == vault.as_posix()  # not asked again
    assert not (tmp_path / "elsewhere").exists()
    assert str(state / "config.toml") in console.text


def test_running_it_again_keeps_the_model_and_cutoff_an_older_version_set(state, vault):
    run(state, Console("", str(vault)))
    config = state / "config.toml"
    older = (
        config.read_text().replace(f'"{LLM}"', '"llama3.2:3b"').replace("min_similarity = 0.55", "min_similarity = 0.6")
    )
    config.write_text(older)
    run(state, Console("", str(vault)))
    assert settings(state)["llm"]["model"] == "llama3.2:3b"
    assert settings(state)["embedding"]["min_similarity"] == 0.6


@pytest.mark.parametrize(
    ("memory_gb", "model"),
    [(8, "bonsai-2:9b"), (15.5, "gemma4:e4b"), (16, "gemma4:e4b"), (64, "gemma4:e4b"), (None, "bonsai-2:9b")],
)
def test_the_model_suggested_suits_the_computers_memory(memory_gb, model):
    assert suggested_llm(memory_gb) == model  # a 16 GB computer may report a little less; None: it doesn't say


def test_a_new_install_gets_the_model_suggested_for_this_computer(state, vault):
    run(state, Console("", str(vault)))
    assert settings(state)["llm"]["model"] == suggested_llm(memory_gb())
    assert settings(state)["embedding"]["min_similarity"] == 0.55


def test_running_it_again_doesnt_start_a_second_tray_or_pair_again(state, vault):
    starts = {"server": Remembers(), "boot": Remembers(), "client": Tray()}
    run(state, Console("", str(vault)), starts=starts)
    console = Console()
    run(state, console, starts=starts, paired=True)
    assert starts["client"].starts["mymind-client"] == 1
    assert "paired already" in console.text


def test_running_it_again_starts_a_tray_that_was_quit(state, vault):
    starts = {"server": Remembers(), "boot": Remembers(), "client": Tray()}
    run(state, Console("", str(vault)), starts=starts)
    starts["client"].quit()
    console = Console()
    run(state, console, starts=starts, paired=True)
    assert starts["client"].is_running
    assert "running now" in console.text


def test_running_it_again_starts_a_server_that_had_stopped(state, vault):
    starts = {"server": Remembers(), "boot": Remembers(), "client": Tray()}
    run(state, Console("", str(vault)), starts=starts)
    run(state, Console(), starts=starts, paired=True, answers=lambda _cfg, wait_s: wait_s > 0)  # down until started
    assert starts["server"].starts["mymind-server"] == 2


def test_running_it_from_another_copy_of_mymind_starts_that_copy(state, vault, monkeypatch):
    starts = {"server": Remembers(), "boot": Remembers(), "client": Tray()}
    run(state, Console("", str(vault)), starts=starts)
    monkeypatch.setattr(sys, "executable", "/elsewhere/bin/python")  # installed again, somewhere else
    _code, servers, clients = run(state, Console(), starts=starts, paired=True)
    assert servers["mymind-server"].argv[0] == "/elsewhere/bin/python"
    assert clients["mymind-client"].argv[0] == "/elsewhere/bin/python"


def test_a_tray_that_doesnt_start_points_to_its_log(state, vault):
    starts = {"server": Remembers(), "boot": Remembers(), "client": Tray(can_start=False)}
    console = Console("", str(vault))
    run(state, console, starts=starts)
    assert "running now" not in console.text
    assert str(starts["client"].jobs["mymind-client"].log) in console.text


def test_a_shortcut_the_system_doesnt_allow_yet_says_how_to_allow_it(state, vault):
    problem = "The shortcut needs your permission: … switch on /opt/py/bin/python3.13."
    starts = {"server": Remembers(), "boot": Remembers(), "client": Tray(shortcut_problem=problem)}
    console = Console("", str(vault))
    run(state, console, starts=starts)
    assert "/opt/py/bin/python3.13" in console.text


def test_running_it_again_to_share_with_other_devices_opens_the_server_to_the_network(state, vault):
    run(state, Console("", str(vault)))
    run(state, Console("2"))
    assert settings(state)["host"] == ALL_INTERFACES
    assert settings(state)["vault"] == vault.as_posix()


@pytest.mark.parametrize("module", sorted(BACKENDS))
def test_speech_uses_the_package_that_is_installed(state, vault, module):
    run(state, Console("", str(vault)), installed=(module,))
    assert settings(state)["stt"]["backend"] == BACKENDS[module]


def test_a_speech_package_that_is_gone_is_replaced_by_one_that_is_there(state, vault):
    run(state, Console("", str(vault)), installed=("pywhispercpp",))
    console = Console()  # yes to switching
    run(state, console, installed=("mlx_whisper",))
    assert settings(state)["stt"]["backend"] == "mlx"
    assert "whispercpp" in console.text


def test_without_any_speech_package_it_says_how_to_add_one(state, vault):
    console = Console("", str(vault))
    assert run(state, console, installed=())[0] == 0  # typing still works
    assert install_command(suggested_stt()) in console.text


def test_missing_models_are_downloaded(state, vault):
    models = ModelServer()
    console = Console("", str(vault))  # yes to the download
    run(state, console, models=models)
    assert models.models() >= {LLM, f"{EMBED}:latest"}


def test_a_hugging_face_model_in_the_config_is_downloaded_by_the_name_ollama_knows(state, vault):
    run(state, Console("", str(vault)))
    Config.load(state).save({"llm": {"model": "someone/model-GGUF:Q8_0"}})
    models = ModelServer({EMBED})
    run(state, Console(), models=models)
    assert "hf.co/someone/model-GGUF:Q8_0" in models.models()
    assert settings(state)["llm"]["model"] == "hf.co/someone/model-GGUF:Q8_0"


def test_missing_models_are_left_alone_if_you_say_no(state, vault):
    models = ModelServer()
    run(state, Console("", str(vault), "n"), models=models)
    assert models.models() == set()


def test_a_model_server_that_cant_download_is_told_which_models_to_get(state, vault):
    console = Console("", str(vault))
    run(state, console, models=ModelServer(can_pull=False))
    assert LLM in console.text
    assert EMBED in console.text


def test_with_no_model_server_it_says_where_to_get_one_and_finishes(state, vault):
    console = Console("", str(vault))
    code, server, _ = run(state, console, models=ModelServer(running=False, can_pull=False))
    assert code == 0
    assert "mymind-server" in server
    assert "ollama.com" in console.text


def test_ollama_installed_but_not_running_is_asked_to_start(state, vault):
    console = Console("", str(vault))
    run(state, console, models=ModelServer(running=False))
    assert "start it" in console.text


def test_a_download_that_fails_says_how_to_try_again(state, vault):
    console = Console("", str(vault))
    assert run(state, console, models=ModelServer(offline=True))[0] == 0
    assert f"ollama pull {LLM}" in console.text


def test_mymind_setup_with_yes_takes_every_default(state, vault, monkeypatch):
    starts, tray = Remembers(), Tray()
    parts = Parts(
        server_autostart=lambda _at_boot: starts,
        push_to_talk=push_to_talk(tray),
        models=lambda _url: ModelServer({LLM, EMBED}),
        can_run_server=lambda: True,
        pair_here=lambda _state: None,
        paired=lambda: False,
        server_answers=lambda _cfg, _wait_s: True,
        remote=lambda: False,
        ollama=lambda _state: None,
    )
    args = argparse.Namespace(state=state, vault=str(vault), yes=True)
    assert cmd_setup(args, parts) == 0
    assert settings(state)["host"] == THIS_COMPUTER_ONLY
    assert settings(state)["vault"] == vault.as_posix()
    assert "mymind-server" in starts.jobs


def test_a_server_is_seen_to_answer_once_it_listens(tmp_path):
    with socket.socket() as listening:
        listening.bind(("127.0.0.1", 0))
        listening.listen()
        port = listening.getsockname()[1]
        assert server_answers(Config(tmp_path, tmp_path, host=THIS_COMPUTER_ONLY, port=port), wait_s=0)
    assert not server_answers(Config(tmp_path, tmp_path, host=THIS_COMPUTER_ONLY, port=port), wait_s=0)
