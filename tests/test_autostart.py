"""Starting the server and client at login: what each system is left with, through fakes of its own tools."""

import argparse
import logging
import shlex
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from conftest import Launchd, Remembers
from mymind.autostart import (
    AutostartError,
    Job,
    LaunchAgent,
    LaunchDaemon,
    RunKey,
    SystemdUser,
    XdgAutostart,
    job,
    log_to,
)
from mymind.cli import cmd_service
from mymind.client.cli import cmd_service as client_service

JOB = Job(
    "mymind-server",
    ["/opt/py/bin/python", "-m", "mymind.cli", "serve", "--log", "/l/server.log"],
    Path("/l/server.log"),
)


def logging_in(folder: Path) -> Job:
    """JOB with its log in `folder`: a launch daemon makes the log's folder (it runs as you, so it can't later)."""
    return replace(JOB, log=folder / "server.log")


class Systemd:
    """systemctl --user: units read from their files at daemon-reload; each running one as it was when started."""

    def __init__(self, dir_, *, linger_needs_admin=False):
        self.dir, self.units, self.enabled, self.started = dir_, {}, set(), {}
        self.lingering: set[str] = set()  # users whose services run with no one logged in
        self.linger_needs_admin = linger_needs_admin

    @property
    def running(self):
        return set(self.started)

    def __call__(self, argv):
        match list(argv):
            case ["systemctl", "--user", "daemon-reload"]:
                self.units = {p.name: p.read_text() for p in self.dir.glob("*.service")} if self.dir.exists() else {}
            case ["systemctl", "--user", "enable", *now, unit] if unit in self.units:
                self.enabled.add(unit)
                if now == ["--now"]:
                    self.started.setdefault(unit, self.units[unit])  # already running: left as it is
            case ["systemctl", "--user", "restart", unit] if unit in self.units:
                self.started[unit] = self.units[unit]
            case ["loginctl", "enable-linger", user] if not self.linger_needs_admin:
                self.lingering.add(user)
            case ["sudo", "loginctl", "enable-linger", user]:
                self.lingering.add(user)
            case ["systemctl", "--user", "disable", "--now", unit]:
                self.enabled.discard(unit)
                self.started.pop(unit, None)
            case _:
                return 1
        return 0


class Registry(dict):
    def __init__(self):
        super().__init__()
        self.env = {}

    def get(self, name):
        return super().get(name)

    def set(self, name, value):
        self[name] = value

    def delete(self, name):
        self.pop(name, None)

    def set_env(self, name, value):
        self.env[name] = value


@pytest.fixture
def spawned():
    started = []
    return started, lambda argv, env: started.append((list(argv), env))


# ------------------------------------------------------------------ macOS
def test_a_launch_agent_starts_the_job_now_and_at_login_and_restarts_it_after_a_crash(tmp_path):
    launchd = Launchd()
    mac = LaunchAgent(tmp_path, launchd, uid=501)
    status = mac.install(JOB)
    assert status.installed
    running = launchd.loaded["net.mymind.server"]
    assert running["ProgramArguments"] == JOB.argv
    assert running["RunAtLoad"] is True
    assert running["KeepAlive"] == {"SuccessfulExit": False}  # a crash restarts it; quitting doesn't
    assert running["StandardErrorPath"] == str(JOB.log)
    assert Path(status.where) == tmp_path / "Library/LaunchAgents/net.mymind.server.plist"


def test_macos_runs_the_server_at_full_speed(tmp_path):
    agent, daemon = Launchd(), Launchd()
    LaunchAgent(tmp_path / "home", agent, uid=501).install(JOB)
    LaunchDaemon("annie", tmp_path, daemon, tmp_path).install(logging_in(tmp_path))
    for launchd in (agent, daemon):  # any other type slows down the server, and the speech it starts
        assert launchd.loaded["net.mymind.server"]["ProcessType"] == "Interactive"


def test_installing_again_replaces_the_running_agent(tmp_path):
    launchd = Launchd()
    mac = LaunchAgent(tmp_path, launchd, uid=501)
    mac.install(JOB)
    newer = Job(JOB.name, [*JOB.argv, "--port", "9443"], JOB.log)
    mac.install(newer)
    assert launchd.loaded["net.mymind.server"]["ProgramArguments"] == newer.argv


def test_a_launch_agent_with_no_one_at_the_screen_says_so(tmp_path):
    mac = LaunchAgent(tmp_path, Launchd(gui_session=False), uid=501)
    with pytest.raises(AutostartError, match="no one is logged in at this Mac's screen"):
        mac.install(JOB)
    assert not mac.status(JOB).installed  # nothing left that looks installed


def test_a_launch_daemon_starts_at_boot_with_no_one_logged_in_as_you(tmp_path):
    server = logging_in(tmp_path)
    launchd = Launchd(gui_session=False)
    daemons = tmp_path / "LaunchDaemons"
    daemons.mkdir()
    mac = LaunchDaemon("annie", tmp_path / "home", launchd, daemons)
    status = mac.install(server)
    assert status.installed
    assert launchd.domains["net.mymind.server"] == "system"  # not tied to a login
    running = launchd.loaded["net.mymind.server"]
    assert running["UserName"] == "annie"  # not root
    assert running["EnvironmentVariables"]["HOME"] == str(tmp_path / "home")
    assert running["ProgramArguments"] == server.argv
    assert running["KeepAlive"] == {"SuccessfulExit": False}
    assert Path(status.where) == daemons / "net.mymind.server.plist"


def test_installing_a_launch_daemon_again_replaces_it(tmp_path):
    server = logging_in(tmp_path)
    launchd = Launchd()
    mac = LaunchDaemon("annie", tmp_path, launchd, tmp_path)
    mac.install(server)
    newer = Job(server.name, [*server.argv, "--port", "9443"], server.log)
    mac.install(newer)
    assert launchd.loaded["net.mymind.server"]["ProgramArguments"] == newer.argv


def test_installing_a_launch_daemon_again_waits_for_the_old_one_to_go(tmp_path):
    server = logging_in(tmp_path)
    launchd = Launchd(slow_bootout=3)
    mac = LaunchDaemon("annie", tmp_path, launchd, tmp_path)
    mac.install(server)
    newer = Job(server.name, [*server.argv, "--port", "9443"], server.log)
    mac.install(newer)  # launchd is still letting go of the first when it's asked to load the second
    assert launchd.loaded["net.mymind.server"]["ProgramArguments"] == newer.argv


def test_installing_a_launch_agent_again_waits_for_the_old_one_to_go(tmp_path):
    launchd = Launchd(slow_bootout=3)
    mac = LaunchAgent(tmp_path, launchd, uid=501)
    mac.install(JOB)
    newer = Job(JOB.name, [*JOB.argv, "--port", "9443"], JOB.log)
    mac.install(newer)
    assert launchd.loaded["net.mymind.server"]["ProgramArguments"] == newer.argv


def test_uninstalling_a_launch_daemon_stops_it_and_removes_it(tmp_path):
    server = logging_in(tmp_path)
    launchd = Launchd()
    mac = LaunchDaemon("annie", tmp_path, launchd, tmp_path)
    mac.install(server)
    mac.uninstall(server)
    assert launchd.loaded == {}
    assert not mac.status(server).installed


def test_a_launch_daemon_that_isnt_allowed_says_so(tmp_path):
    server = logging_in(tmp_path)

    def refuses(argv):
        return 1 if argv[0] == "sudo" else 0  # a wrong password, or not an administrator

    with pytest.raises(AutostartError, match="administrator"):
        LaunchDaemon("annie", tmp_path, refuses, tmp_path).install(server)


def test_uninstalling_a_launch_agent_stops_it_and_removes_it(tmp_path):
    launchd = Launchd()
    mac = LaunchAgent(tmp_path, launchd, uid=501)
    mac.install(JOB)
    assert not mac.uninstall(JOB).installed
    assert launchd.loaded == {}
    assert not mac.status(JOB).installed


# ------------------------------------------------------------------ Linux
def test_a_systemd_user_unit_runs_the_job_now_and_at_login_and_restarts_it_after_a_crash(tmp_path):
    unit_dir = tmp_path / ".config/systemd/user"
    systemd = Systemd(unit_dir)
    SystemdUser(tmp_path, systemd).install(Job(JOB.name, JOB.argv, JOB.log, env={"MYMIND_STATE": "/srv/my mind"}))
    assert "mymind-server.service" in systemd.running
    unit = systemd.units["mymind-server.service"]
    assert f"ExecStart={shlex.join(JOB.argv)}" in unit
    assert "Restart=on-failure" in unit
    assert "Environment='MYMIND_STATE=/srv/my mind'" in unit
    assert "WantedBy=default.target" in unit


def test_installing_a_systemd_unit_again_restarts_it_with_the_new_settings(tmp_path):
    systemd = Systemd(tmp_path / ".config/systemd/user")
    linux = SystemdUser(tmp_path, systemd)
    linux.install(JOB)
    linux.install(Job(JOB.name, [*JOB.argv, "--changed"], JOB.log))
    assert "--changed" in systemd.started["mymind-server.service"]
    assert "mymind-server.service" in systemd.enabled  # and at login


@pytest.mark.parametrize("needs_admin", [False, True])
def test_a_systemd_unit_at_boot_keeps_running_with_no_one_logged_in(tmp_path, needs_admin):
    systemd = Systemd(tmp_path / ".config/systemd/user", linger_needs_admin=needs_admin)
    SystemdUser(tmp_path, systemd, user="annie", at_boot=True).install(JOB)
    assert "annie" in systemd.lingering
    assert "mymind-server.service" in systemd.running


def test_a_systemd_unit_that_wont_start_says_so(tmp_path):
    with pytest.raises(AutostartError):
        SystemdUser(tmp_path, lambda argv: 1).install(JOB)


def test_uninstalling_a_systemd_unit_stops_it_and_removes_it(tmp_path):
    systemd = Systemd(tmp_path / ".config/systemd/user")
    linux = SystemdUser(tmp_path, systemd)
    linux.install(JOB)
    linux.uninstall(JOB)
    assert systemd.running == set()
    assert systemd.units == {}
    assert not linux.status(JOB).installed


def test_the_tray_client_starts_with_the_desktop_session_on_linux(tmp_path, spawned, monkeypatch):
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    started, spawn = spawned
    client = Job("mymind-client", ["/opt/py/bin/python", "-m", "mymind.client.cli", "run"], Path("/l/c.log"))
    xdg = XdgAutostart(tmp_path, spawn)
    status = xdg.install(client)
    entry = Path(status.where).read_text()
    assert Path(status.where) == tmp_path / ".config/autostart/mymind-client.desktop"
    assert f"Exec={shlex.join(client.argv)}" in entry
    assert "Terminal=false" in entry
    assert started == [(client.argv, {})]  # and it's running now, not only from the next login
    xdg.uninstall(client)
    assert not xdg.status(client).installed


# ------------------------------------------------------------------ Windows
def test_the_run_key_starts_the_job_at_login_and_now(spawned):
    started, spawn = spawned
    registry = Registry()
    win = RunKey(registry, spawn)
    argv = [r"C:\Users\me\My Python\pythonw.exe", "-m", "mymind.client.cli", "run"]
    status = win.install(Job("mymind-client", argv, Path("c.log"), env={"MYMIND_CLIENT_DIR": r"D:\mm"}))
    assert registry["mymind-client"] == subprocess.list2cmdline(argv)
    assert '"C:\\Users\\me\\My Python\\pythonw.exe"' in registry["mymind-client"]  # quoted: the path has a space
    assert registry.env == {"MYMIND_CLIENT_DIR": r"D:\mm"}
    assert started[0][0] == argv
    assert status.where.endswith(r"CurrentVersion\Run\mymind-client")
    win.uninstall(Job("mymind-client", argv, Path("c.log")))
    assert "mymind-client" not in registry


# ------------------------------------------------------------------ every system
def strategies(tmp_path, spawn):
    (tmp_path / "LaunchDaemons").mkdir()  # (it's always there on a Mac)
    return {
        "launch agent": LaunchAgent(tmp_path, Launchd(), uid=501),
        "launch daemon": LaunchDaemon("annie", tmp_path, Launchd(), dir_=tmp_path / "LaunchDaemons"),
        "systemd": SystemdUser(tmp_path, Systemd(tmp_path / ".config/systemd/user")),
        "desktop autostart": XdgAutostart(tmp_path, spawn),
        "run key": RunKey(Registry(), spawn),
    }


@pytest.mark.parametrize("system", ["launch agent", "launch daemon", "systemd", "desktop autostart", "run key"])
def test_a_start_set_up_for_another_copy_of_mymind_isnt_current(system, tmp_path, spawned, monkeypatch):
    server = logging_in(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / ".config"))
    starts = strategies(tmp_path, spawned[1])[system]
    assert not starts.status(server).installed
    starts.install(server)
    assert starts.status(server).current
    moved = Job(server.name, ["/elsewhere/bin/python", *server.argv[1:]], server.log)  # MyMind installed somewhere else
    assert starts.status(moved).installed
    assert not starts.status(moved).current


# ------------------------------------------------------------------ the job itself
@pytest.mark.parametrize("name", ["mymind-server", "mymind-client"])
def test_a_jobs_command_runs_this_installs_mymind(name, tmp_path):
    j = job(name, [], tmp_path / "x.log")
    assert j.argv[-2:] == ["--log", str(tmp_path / "x.log")]
    r = subprocess.run([*j.argv[:-2], "--help"], capture_output=True, text=True, check=False)  # noqa: S603 - our own
    assert r.returncode == 0
    assert "usage: mymind" in r.stdout


def test_where_settings_live_goes_with_the_job(monkeypatch, tmp_path):
    monkeypatch.setenv("MYMIND_CLIENT_DIR", str(tmp_path))
    assert job("mymind-client", ["run"], tmp_path / "c.log").env == {"MYMIND_CLIENT_DIR": str(tmp_path)}


@pytest.fixture
def restore_output(monkeypatch):
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    for h in root.handlers:
        if h not in handlers:
            h.close()
    root.handlers[:], root.level = handlers, level


def test_without_a_terminal_output_and_logging_go_to_the_log(tmp_path, restore_output):
    log = tmp_path / "logs" / "server.log"
    out = log_to(log)
    print("MyMind server on https://0.0.0.0:8443")
    logging.getLogger("mymind.test").warning("model not running")
    out.flush()
    text = log.read_text()
    assert "MyMind server on" in text
    assert "WARNING mymind.test: model not running" in text


def test_a_big_log_is_set_aside_at_start(tmp_path, restore_output):
    log = tmp_path / "client.log"
    log.write_text("x" * 20)
    log_to(log, max_bytes=10)
    print("fresh")
    assert log.read_text() == "fresh\n"
    assert (tmp_path / "client.log.1").read_text() == "x" * 20


# ------------------------------------------------------------------ the commands
def test_mymind_service_install_runs_the_server_with_this_state_folder(cfg, capsys):
    system = Remembers()
    args = argparse.Namespace(state=cfg.state_dir, action="install")
    assert cmd_service(args, system) == 0
    argv = system.jobs["mymind-server"].argv
    assert argv[argv.index("--state") + 1] == str(cfg.state_dir)
    assert "serve" in argv
    assert str(cfg.state_dir / "logs" / "server.log") in capsys.readouterr().out
    cmd_service(argparse.Namespace(state=cfg.state_dir, action="status"), system)
    assert "starts when you log in: yes" in capsys.readouterr().out


def test_the_server_isnt_installed_before_mymind_init(tmp_path, capsys):
    system = Remembers()
    assert cmd_service(argparse.Namespace(state=tmp_path / "new", action="install"), system) == 1
    assert system.jobs == {}
    assert "mymind init" in capsys.readouterr().err


def test_an_unpaired_client_can_be_installed_and_says_it_will_ask_to_pair(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MYMIND_CLIENT_DIR", str(tmp_path))
    system = Remembers()
    assert client_service(argparse.Namespace(action="install"), system) == 0
    assert system.jobs["mymind-client"].argv[-3:] == ["run", "--log", str(tmp_path / "client.log")]
    assert "pairing page in your browser" in capsys.readouterr().out


class Refuses(Remembers):
    def install(self, j):
        raise AutostartError("no one is logged in at this Mac's screen")


def test_a_service_the_system_wont_start_is_reported(cfg, capsys):
    cfg.write_default()
    assert cmd_service(argparse.Namespace(state=cfg.state_dir, action="install"), Refuses()) == 1
    assert "no one is logged in" in capsys.readouterr().err
