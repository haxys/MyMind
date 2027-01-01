"""The client state machine, with a fake mic and speaker (no audio hardware in CI)."""

import re
import time
import wave

import numpy as np
import pytest

from conftest import FakeLlm, TlsServer, wait_for
from mymind.client.app import ClientApp, State
from mymind.client.config import ClientConfig
from mymind.client.connection import Server, fetch_server_cert, pair
from mymind.client.control import ControlServer, send_control
from mymind.client.link import NOT_PAIRED, UNPAIRED
from mymind.local import pair_on_this_machine
from mymind.nlu.parser import Parser
from mymind.server.auth import Devices
from mymind.speech.audio import float_to_pcm16


class FakeRecorder:
    def __init__(self, on_chunk, device=None):
        self.on_chunk = on_chunk
        self.active = False
        self.opened = 0
        self._frames = []

    def start(self):
        self.active = True
        self.opened += 1
        self._frames = []

    def feed(self, seconds=1.0, level=0.3):
        t = np.arange(int(16000 * seconds)) / 16000
        pcm = float_to_pcm16(level * np.sin(2 * np.pi * 220 * t))
        for i in range(0, len(pcm), 3200):
            self._frames.append(pcm[i : i + 3200])
            self.on_chunk(pcm[i : i + 3200], level)

    def stop(self):
        self.active = False
        return b"".join(self._frames)


class FakePlayer:
    def __init__(self):
        self.played = []

    def play(self, audio, sr):
        self.played.append((audio.size, sr))

    def on_idle(self, cb):
        cb()


@pytest.fixture
def make_app(monkeypatch, tmp_path):
    monkeypatch.setenv("MYMIND_CLIENT_DIR", str(tmp_path / "client"))

    def make(url, token, pem, pair_here=None, **cfg_kw):
        cfg = ClientConfig(server=url, device="laptop", **cfg_kw)
        return ClientApp(cfg, token, pem, mic=FakeRecorder, speaker=FakePlayer(), pair_here=pair_here)

    return make


@pytest.fixture
def paired(tls_server):
    url, cfg = tls_server
    pem = fetch_server_cert(url)
    return url, pair(url, Devices(cfg.state_dir).new_code(), "laptop", pem), pem, cfg


def test_tap_to_start_tap_to_stop(paired, make_app):
    url, token, pem, _scfg = paired
    a = make_app(url, token, pem)
    states = []
    a.subscribe(lambda x: states.append(x.state))
    a.shortcut_down()  # tap 1
    assert a.state == State.LISTENING
    assert a.recorder.active
    a.shortcut_up()  # releasing does nothing in tap mode
    assert a.state == State.LISTENING
    a.recorder.feed(1.0)
    a.shortcut_down()  # tap 2
    assert wait_for(lambda: a.state == State.IDLE, 10)
    assert not a.recorder.active
    assert a.last_transcript == "remember that Sam recommended Piranesi"
    assert states[:2] == [State.LISTENING, State.THINKING]
    assert State.SPEAKING in states
    assert len(a.player.played) >= 3  # you hear: open chirp, close chirp, the reply


def test_after_pairing_again_the_next_capture_goes_to_the_new_server(paired, make_app):
    url, token, pem, _ = paired
    a = make_app("https://127.0.0.1:1", "old-token", "not a certificate")
    a.use_server(url, token, pem)
    a.shortcut_down()
    a.recorder.feed(0.5)
    a.shortcut_down()
    assert wait_for(lambda: a.state == State.IDLE, 10)
    assert a.last_transcript == "remember that Sam recommended Piranesi"


def test_hold_mode(paired, make_app):
    url, token, pem, _ = paired
    a = make_app(url, token, pem, mode="hold")
    a.shortcut_down()
    a.recorder.feed(0.5)
    a.shortcut_up()
    assert wait_for(lambda: a.state == State.IDLE, 10)


def test_tap_mode_times_out_so_the_mic_cannot_be_left_open(paired, make_app):
    url, token, pem, _ = paired
    a = make_app(url, token, pem, tap_timeout_s=1)
    a.shortcut_down()
    a.recorder.feed(0.5)
    assert wait_for(lambda: not a.recorder.active, 5)
    assert wait_for(lambda: a.state == State.IDLE, 10)


def test_stop_on_silence(paired, make_app):
    url, token, pem, _ = paired
    a = make_app(url, token, pem, stop_on_silence=True, silence_s=0.3)
    a.shortcut_down()
    a.recorder.feed(0.5, level=0.3)
    a.recorder.feed(0.4, level=0.0)  # 100 ms chunks arrive instantly here; time-based check needs real time
    time.sleep(0.35)
    a.recorder.feed(0.1, level=0.0)
    assert wait_for(lambda: a.state == State.IDLE, 10)


def test_server_unreachable_queues_the_recording(make_app, tmp_path):
    a = make_app("https://127.0.0.1:9", "tok", "-----BEGIN CERTIFICATE-----\n-----END CERTIFICATE-----\n")
    a.shortcut_down()
    a.recorder.feed(1.0)
    a.shortcut_down()
    assert wait_for(lambda: a.state == State.OFFLINE, 10)
    assert a.queued_count() == 1


def test_control_socket_toggles(paired, make_app):
    url, token, pem, _ = paired
    a = make_app(url, token, pem)
    ctl = ControlServer(a)
    ctl.start()
    try:
        send_control(a.cfg, "toggle")
        assert wait_for(lambda: a.state == State.LISTENING, 5)
        a.recorder.feed(0.5)
        send_control(a.cfg, "toggle")
        assert wait_for(lambda: a.state == State.IDLE, 10)
        # a wrong secret is ignored
        import socket

        port = (a.cfg.dir / "control").read_text().split()[0]
        with socket.create_connection(("127.0.0.1", int(port))) as s:
            s.sendall(b"wrongsecret toggle\n")
        time.sleep(0.3)
        assert a.state == State.IDLE
    finally:
        ctl.stop()


def test_a_silent_microphone_is_reported(paired, make_app):
    url, token, pem, _ = paired
    a = make_app(url, token, pem)
    a.shortcut_down()
    a.recorder.feed(1.0, level=0.0)  # e.g. Windows privacy setting blocks the mic: the OS sends zeros
    a.shortcut_down()
    assert wait_for(lambda: a.state == State.IDLE, 10)
    assert "silence" in a.mic_problem


def test_the_problem_clears_once_you_are_heard(paired, make_app):
    url, token, pem, _ = paired
    a = make_app(url, token, pem)
    for level in (0.0, 0.3):
        a.shortcut_down()
        a.recorder.feed(1.0, level=level)
        a.shortcut_down()
        assert wait_for(lambda: a.state == State.IDLE, 10)
    assert a.mic_problem == ""


# ------------------------------------------------------------ staying connected
def _watching(make_app, url, token, pem):
    a = make_app(url, token, pem, check_every_s=0.2, retry_max_s=0.4)
    a.watch()
    return a


def test_the_icon_shows_the_server_going_and_coming_back_without_you_talking(server, paired, make_app):
    url, token, pem, _ = paired
    a = _watching(make_app, url, token, pem)
    try:
        server.stop()
        assert wait_for(lambda: a.state == State.OFFLINE, 10)
        server.start()
        assert wait_for(lambda: a.state == State.IDLE, 10)
    finally:
        a.stop_watching()


def test_a_capture_made_while_the_server_was_away_is_sent_when_its_back(server, paired, make_app):
    url, token, pem, _scfg = paired
    server.stop()
    a = make_app(url, token, pem, check_every_s=0.2, retry_max_s=0.4)
    a.shortcut_down()
    a.recorder.feed(1.0)
    a.shortcut_down()
    assert wait_for(lambda: a.state == State.OFFLINE, 10)
    assert a.queued_count() == 1
    heard_before = len(a.player.played)
    server.start()
    a.watch()
    try:
        assert wait_for(lambda: a.last_reply.startswith("Saved"), 15)
        assert a.queued_count() == 0  # sent, and the clip deleted
        assert len(a.player.played) == heard_before  # no reply read out later, out of the blue
    finally:
        a.stop_watching()


def test_a_saved_capture_keeps_the_time_it_was_spoken(server, paired, make_app):
    url, token, pem, scfg = paired
    a = make_app(url, token, pem)
    a.cfg.queue_dir.mkdir(parents=True)
    t = np.arange(16000) / 16000
    with wave.open(str(a.cfg.queue_dir / "2026-12-01T090000-0500.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(float_to_pcm16(0.3 * np.sin(2 * np.pi * 220 * t)))
    a.watch()
    try:
        assert wait_for(lambda: a.queued_count() == 0, 15)
    finally:
        a.stop_watching()
    assert list((scfg.vault / "cards").glob("2026-12-01-0900-*.md"))


def test_an_unpaired_device_is_told_to_pair_again_instead_of_retrying(paired, make_app):
    url, token, pem, scfg = paired
    Devices(scfg.state_dir).revoke("laptop")
    a = _watching(make_app, url, token, pem)
    try:
        assert wait_for(lambda: a.state == State.ERROR, 10)
        assert a.server_problem == UNPAIRED
    finally:
        a.stop_watching()


def test_the_tray_hears_when_the_servers_notes_need_backing_up(paired, make_app):
    url, token, pem, _ = paired
    a = _watching(make_app, url, token, pem)  # the test server has no backup folder
    try:
        assert wait_for(lambda: "backup folder" in a.backup_warning, 10)
    finally:
        a.stop_watching()


def test_a_first_start_works_right_away_and_pairs_in_the_background(server, make_app):
    state = server.cfg.state_dir
    text = server.cfg.config_path.read_text()
    server.cfg.config_path.write_text(re.sub(r"(?m)^port\s*=.*$", f"port = {server.port}", text))
    a = make_app(
        "", "", "", check_every_s=0.2, retry_max_s=0.4, pair_here=lambda: pair_on_this_machine(a.cfg, state, wait_s=0)
    )
    assert a.server_problem == NOT_PAIRED
    a.shortcut_down()  # talking before it's paired: kept, not lost
    a.recorder.feed(1.0)
    a.shortcut_down()
    assert wait_for(lambda: a.queued_count() == 1, 10)
    a.watch()
    try:
        assert wait_for(lambda: a.paired, 10)
        assert wait_for(lambda: a.queued_count() == 0, 15)  # and then sent
        assert a.server_problem == ""
    finally:
        a.stop_watching()


class ScriptedSTT:
    """Hears each line in turn."""

    name = "scripted"

    def __init__(self, *lines):
        self.lines = list(lines)

    def load(self):
        pass

    def transcribe(self, audio, hints=None, language=None):
        return self.lines.pop(0)


def test_the_icon_asks_while_a_question_waits_and_the_next_tap_answers_it(cfg, make_app):
    understands = Parser(FakeLlm({"intent": "remember", "title": "Coffee with Zanele", "type": "event", "when": None,
                                  "people": ["Zanele"], "places": [], "tags": []}))  # fmt: skip
    server = TlsServer(cfg, stt=ScriptedSTT("Remember I had coffee with Zanele.", "yes"), parser=understands).start()
    try:
        pem = fetch_server_cert(server.url)
        a = make_app(server.url, pair(server.url, Devices(cfg.state_dir).new_code(), "laptop", pem), pem)
        a.shortcut_down()
        a.recorder.feed(1.0)
        a.shortcut_down()
        assert a.last_reply.endswith("Zanele is new. Create a page for them?")
        assert a.state == State.CONFIRM
        a.shortcut_down()  # the answer
        assert a.state == State.LISTENING
        a.recorder.feed(1.0)
        a.shortcut_down()
        assert a.last_reply == "Created a page for Zanele."
        assert a.state == State.IDLE
    finally:
        server.stop()


def test_a_second_tray_doesnt_start_while_one_runs(paired, make_app, capsys):
    from mymind.client.cli import main

    url, token, pem, _ = paired
    a = make_app(url, token, pem)
    ctl = ControlServer(a)
    ctl.start()
    try:
        assert main(["run"]) == 0  # returns at once, rather than a second tray and shortcut
        assert "already running" in capsys.readouterr().out
    finally:
        ctl.stop()


def test_a_tray_that_stopped_without_cleaning_up_doesnt_block_the_next(make_app, tmp_path):
    import socket

    from mymind.client.control import tray_running

    a = make_app("", "", "")
    with socket.socket() as gone:
        gone.bind(("127.0.0.1", 0))
        port = gone.getsockname()[1]
    (a.cfg.dir).mkdir(parents=True, exist_ok=True)
    (a.cfg.dir / "control").write_text(f"{port} secret\n")  # left by a tray that crashed
    assert not tray_running(a.cfg)


def test_a_running_client_says_whether_its_shortcut_works(make_app, capsys):
    from mymind.client.cli import main
    from mymind.client.control import RunningTray

    a = make_app("", "", "")
    ctl = ControlServer(a)
    ctl.start()
    try:
        problem = "The shortcut needs your permission: in System Settings > … switch on /opt/py/bin/python3.13."
        a.report_shortcut(problem)
        assert RunningTray(a.cfg).shortcut_problem() == problem
        assert main(["shortcut"]) == 0
        assert problem in capsys.readouterr().out
        a.report_shortcut("")
        assert RunningTray(a.cfg).shortcut_problem() == ""
    finally:
        ctl.stop()


def test_a_running_tray_can_be_asked_to_quit(make_app):
    import threading

    from mymind.client.control import RunningTray

    a = make_app("", "", "")
    asked = threading.Event()
    ctl = ControlServer(a, quit=asked.set)
    ctl.start()
    try:
        tray = RunningTray(a.cfg)
        assert tray.running()
        tray.quit()
        assert asked.wait(5)
    finally:
        ctl.stop()
    assert not RunningTray(a.cfg).running()
    RunningTray(a.cfg).quit()  # nothing to quit: no error


@pytest.fixture
def counting(cfg):
    """A server asked, out loud, something that needs counting."""
    for day in range(1, 9):
        note = f"---\ntitle: Bouldering {day}\ntype: event\noccurred: 2026-04-0{day}\n---\nAn evening of bouldering.\n"
        (cfg.vault / f"bouldering-{day}.md").write_text(note, encoding="utf-8")
    llm = FakeLlm(asked={"asks": "how_many", "event": "I went bouldering", "when": None}, tells=lambda _note: True)
    server = TlsServer(cfg, stt=ScriptedSTT("How many times did I go bouldering?"), parser=Parser(llm)).start()
    yield server
    server.stop()


def test_while_it_counts_it_says_so_and_goes_on_thinking(counting, make_app):
    url, pem = counting.url, fetch_server_cert(counting.url)
    a = make_app(url, pair(url, Devices(counting.cfg.state_dir).new_code(), "laptop", pem), pem)
    heard = []
    a.player.play = lambda _audio, _rate: heard.append(a.state)
    a.shortcut_down()
    a.recorder.feed(1.0)
    a.shortcut_down()
    assert wait_for(lambda: a.state == State.IDLE, 10)
    assert a.last_reply.startswith("I count 8,")
    assert heard[-2:] == [State.THINKING, State.SPEAKING]  # "Let me count.", then the count


@pytest.mark.parametrize(
    ("speak", "spoken"), [(True, ["audio", "transcript", "reply", "audio"]), (False, ["transcript", "reply"])]
)
def test_what_it_says_meanwhile_is_ordinary_audio_to_an_older_client(counting, speak, spoken):
    url, pem = counting.url, fetch_server_cert(counting.url)
    capture = Server(url, pair(url, Devices(counting.cfg.state_dir).new_code(), "laptop", pem), pem).capture()
    capture.start(speak=speak)
    capture.send_audio(b"\0\0" * 1600)
    assert [e.type for e in capture.finish()] == [*spoken, "done"]


def test_during_an_interview_the_icon_waits_for_the_answer_then_stops_waiting(cfg, make_app):
    from test_interview import Subjects

    cfg.interview.wait_s = 0.5
    server = TlsServer(cfg, stt=ScriptedSTT("Ask me something."), questions=Subjects("the garden")).start()
    try:
        pem = fetch_server_cert(server.url)
        a = make_app(server.url, pair(server.url, Devices(cfg.state_dir).new_code(), "laptop", pem), pem)
        a.shortcut_down()
        a.recorder.feed(1.0)
        a.shortcut_down()
        assert a.last_reply == "Tell me about the garden."
        assert a.state == State.CONFIRM
        assert wait_for(lambda: a.state == State.IDLE, timeout=3)  # no answer: the interview ended quietly
    finally:
        server.stop()
