"""Backups: a copy of the vault that can be restored, and an honest answer to "when was the last one?"."""

import argparse
import threading
from datetime import UTC, datetime, timedelta

import pytest
from dulwich import porcelain
from fastapi.testclient import TestClient

from conftest import wait_for
from mymind.cli import cmd_backup
from mymind.core.backup import MIRROR, Backup, BackupError, TimeMachine, keep_backing_up
from mymind.core.history import History
from mymind.server.app import create_app
from mymind.server.auth import Devices

NOW = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)


class Clock:
    def __init__(self):
        self.now = NOW

    def __call__(self):
        return self.now


@pytest.fixture
def history(vault):
    h = History(vault)
    h.ensure()
    h.commit("seed")
    return h


@pytest.fixture
def drive(tmp_path):
    d = tmp_path / "external" / "MyMind"
    d.mkdir(parents=True)
    return d


def restored(drive, tmp_path, name="restored"):
    """What you'd get back from the backup alone."""
    porcelain.clone(str(drive / MIRROR), str(tmp_path / name), checkout=True)
    return tmp_path / name


def test_a_backup_can_be_restored_with_the_vaults_notes(vault, history, drive, tmp_path):
    Backup(vault, tmp_path / "state", str(drive)).run()
    back = restored(drive, tmp_path)
    note = next((vault / "cards").glob("*.md"))
    assert (back / "cards" / note.name).read_text() == note.read_text()
    assert "git clone vault.git" in (drive / "README.txt").read_text()


def test_the_next_backup_brings_the_copy_up_to_date(vault, history, drive, tmp_path):
    backup = Backup(vault, tmp_path / "state", str(drive))
    backup.run()
    (vault / "cards" / "new-idea.md").write_text("# New idea\n\nWritten after the first backup.\n")
    history.commit("add: new idea")
    backup.run()
    assert "after the first backup" in (restored(drive, tmp_path) / "cards" / "new-idea.md").read_text()


def test_the_servers_settings_are_backed_up_too(vault, history, drive, cfg):
    Backup(vault, cfg.state_dir, str(drive)).run()
    assert (drive / "config.toml").read_text() == cfg.config_path.read_text()


def test_an_unplugged_drive_is_reported_and_nothing_is_written_in_its_place(vault, history, tmp_path):
    gone = tmp_path / "Volumes" / "Backup"
    backup = Backup(vault, tmp_path / "state", str(gone), now=Clock())
    with pytest.raises(BackupError, match="Is the drive connected"):
        backup.run()
    assert not gone.exists()
    status = backup.status()
    assert status.due
    assert "Is the drive connected" in status.error


def test_with_no_backup_at_all_it_says_how_to_set_one_up(vault, tmp_path):
    status = Backup(vault, tmp_path / "state", now=Clock()).status()
    assert status.due
    assert status.last is None
    assert "Choose a backup folder" in status.advice


def test_a_recent_backup_is_fine_and_an_old_one_is_flagged(vault, history, drive, tmp_path):
    clock = Clock()
    backup = Backup(vault, tmp_path / "state", str(drive), warn_after_days=7, now=clock)
    backup.run()
    assert not backup.status().due
    clock.now = NOW + timedelta(days=8)
    status = backup.status()
    assert status.due
    assert status.by == "MyMind"
    assert "8 days ago" in status.advice


def test_it_backs_up_daily_not_constantly(vault, history, drive, tmp_path):
    clock = Clock()
    backup = Backup(vault, tmp_path / "state", str(drive), now=clock)
    assert backup.due_to_run()
    backup.run()
    clock.now = NOW + timedelta(hours=23)
    assert not backup.due_to_run()
    clock.now = NOW + timedelta(days=1)
    assert backup.due_to_run()


def test_the_server_keeps_backing_up_while_it_runs(vault, history, drive, tmp_path):
    backup = Backup(vault, tmp_path / "state", str(drive))
    stop = threading.Event()
    t = threading.Thread(target=keep_backing_up, args=(backup, stop, 0.05), daemon=True)
    t.start()
    try:
        assert wait_for((drive / MIRROR).exists)
    finally:
        stop.set()
        t.join(5)
    assert not backup.status().due


# ------------------------------------------------------------------ Time Machine
class Tmutil:
    """tmutil's answers, as on a Mac with Time Machine set up."""

    def __init__(self, excluded=False, latest="/Volumes/TM/2026-12-18-101500.previous"):
        self.excluded, self.latest = excluded, latest

    def __call__(self, argv):
        if argv[1] == "isexcluded":
            word = "Excluded" if self.excluded else "Included"
            return 0, f"[{word}]   {argv[2]}\n"
        return (0, self.latest + "\n") if self.latest else (1, "")


def test_a_time_machine_backup_that_includes_the_vault_counts(vault, tmp_path):
    status = Backup(vault, tmp_path / "state", system=TimeMachine(Tmutil()), now=Clock()).status()
    assert not status.due
    assert status.by == "Time Machine"
    assert status.last.date().isoformat() == "2026-12-18"


@pytest.mark.parametrize("tm", [Tmutil(excluded=True), Tmutil(latest=None)])
def test_time_machine_doesnt_count_if_it_skips_the_vault_or_has_never_run(vault, tmp_path, tm):
    status = Backup(vault, tmp_path / "state", system=TimeMachine(tm), now=Clock()).status()
    assert status.due
    assert "or include the vault in Time Machine" in status.advice


# ------------------------------------------------------------------ server and command line
@pytest.fixture
def browser(cfg):
    with TestClient(create_app(cfg, watch=False), base_url="https://testserver") as c:
        code = Devices(cfg.state_dir).new_code()
        c.post("/api/login", json={"code": code, "device": "browser"})
        yield c


def test_the_status_says_when_the_notes_need_backing_up(browser):
    backup = browser.get("/api/status").json()["backup"]
    assert backup["due"] is True
    assert "Choose a backup folder" in backup["advice"]


def test_choosing_a_backup_folder_in_settings_backs_up_right_away(cfg, browser, drive):
    History(cfg.vault).ensure()
    r = browser.put("/api/settings", json={"changes": {"backup.dir": str(drive)}}, headers={"X-MyMind": "1"})
    assert r.status_code == 200
    assert wait_for(lambda: not browser.get("/api/status").json()["backup"]["due"])
    assert (drive / MIRROR).exists()
    assert "dir = " in cfg.config_path.read_text()  # kept for the next start


def test_a_backup_folder_that_doesnt_exist_is_refused(cfg, browser, tmp_path):
    missing = str(tmp_path / "nowhere")
    r = browser.put("/api/settings", json={"changes": {"backup.dir": missing}}, headers={"X-MyMind": "1"})
    assert r.status_code == 400
    assert "isn't a folder" in r.json()["detail"]


def test_mymind_backup_from_the_command_line(cfg, drive, capsys):
    History(cfg.vault).ensure()
    assert cmd_backup(argparse.Namespace(state=cfg.state_dir, to=str(drive), status=False)) == 0
    out = capsys.readouterr().out
    assert f"Backed up the vault to {drive}" in out
    assert "Last backup: 20" in out
    assert cmd_backup(argparse.Namespace(state=cfg.state_dir, to=str(drive / "x"), status=False)) == 1
