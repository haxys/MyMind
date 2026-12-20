"""Pairing from the browser page the client serves, and from the terminal, against a real TLS server."""

import argparse
import re
from pathlib import Path

import httpx
import pytest

from conftest import TlsServer, wait_for
from mymind.certs import fingerprint
from mymind.client.cli import cmd_pair
from mymind.client.config import ClientConfig
from mymind.client.connection import Server
from mymind.client.pairing import PairingError, server_url
from mymind.client.pairing_page import PairingPage
from mymind.config import Config, EmbedConfig, LlmConfig, SttConfig, TtsConfig
from mymind.local import ThisComputer, pair_on_this_machine
from mymind.server.auth import Devices
from mymind.server.tls import ensure_cert


@pytest.mark.parametrize(
    ("typed", "url"),
    [
        ("my-server.local", "https://my-server.local:8443"),
        (" my-server.local/ ", "https://my-server.local:8443"),
        ("192.168.1.20:9443", "https://192.168.1.20:9443"),
        ("https://my-server.local:8443", "https://my-server.local:8443"),
        ("[fe80::1]", "https://[fe80::1]:8443"),
    ],
)
def test_the_server_can_be_typed_as_just_its_name(typed, url):
    assert server_url(typed) == url


@pytest.mark.parametrize("typed", ["", "http://my-server.local", "my-server.local:port"])
def test_a_server_address_that_cant_work_is_explained(typed):
    with pytest.raises(PairingError):
        server_url(typed)


@pytest.fixture
def client_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("MYMIND_CLIENT_DIR", str(tmp_path / "client"))
    return tmp_path / "client"


@pytest.fixture
def page(client_dir):
    p = PairingPage(ClientConfig.load()).start()
    yield p
    p.close()


@pytest.fixture
def browser(page):
    with httpx.Client(base_url=f"http://{page.address}") as c:
        yield c


def _step(browser, page, step, **body):
    return browser.post(f"/{step}", json={"k": page.secret, **body})


def test_the_page_pairs_this_device_with_the_server(tls_server, page, browser):
    url, scfg = tls_server
    assert browser.get("/", params={"k": page.secret}).status_code == 200
    r = _step(browser, page, "reach", server=url.removeprefix("https://"))
    server_cert, _ = ensure_cert(scfg.state_dir)
    assert r.json()["fingerprint"] == fingerprint(server_cert.read_text())  # what you compare with the server's
    r = _step(browser, page, "pair", code=Devices(scfg.state_dir).new_code(), device="study laptop")
    assert r.status_code == 200
    assert r.json() == {"server": url, "device": "study laptop"}
    assert page.done.is_set()
    saved = ClientConfig.load()  # from now on, the client starts paired
    assert saved.server == url
    assert Server(url, saved.load_token(), saved.cert_path.read_text()).status()["device"] == "study laptop"


def test_a_wrong_code_says_so_and_leaves_the_device_unpaired(tls_server, page, browser):
    url, _ = tls_server
    _step(browser, page, "reach", server=url)
    r = _step(browser, page, "pair", code="000000", device="laptop")
    assert r.status_code == 400
    assert "new code" in r.json()["error"]
    assert not page.done.is_set()
    assert not ClientConfig.load().server


def test_a_server_that_doesnt_answer_is_explained(page, browser):
    r = _step(browser, page, "reach", server="127.0.0.1:1")
    assert r.status_code == 400
    assert "Can't reach https://127.0.0.1:1" in r.json()["error"]


def test_cancelling_ends_without_pairing(page, browser):
    assert _step(browser, page, "cancel").status_code == 200
    assert page.done.is_set()
    assert page.paired is None


def test_the_page_needs_its_secret(page, browser):
    assert browser.get("/").status_code == 404
    assert browser.get("/", params={"k": "guess"}).status_code == 404
    assert browser.post("/cancel", json={"k": "guess"}).status_code == 403
    assert not page.done.is_set()


def test_another_website_cant_drive_the_page(page, browser):
    # A form post from another site can't set a JSON content type; DNS rebinding arrives with another Host.
    form = browser.post("/cancel", data={"k": page.secret})
    rebound = browser.post("/cancel", json={"k": page.secret}, headers={"Host": "evil.example:80"})
    assert (form.status_code, rebound.status_code) == (403, 403)
    assert not page.done.is_set()


def test_pairing_from_the_terminal(tls_server, client_dir, capsys):
    url, scfg = tls_server
    code = Devices(scfg.state_dir).new_code()
    args = argparse.Namespace(server=url.removeprefix("https://"), code=code, name="desk", fingerprint=None, yes=True)
    assert cmd_pair(args) == 0
    assert "Paired with" in capsys.readouterr().out
    assert ClientConfig.load().server == url


def test_a_fingerprint_that_doesnt_match_stops_pairing(tls_server, client_dir, capsys):
    url, scfg = tls_server
    code = Devices(scfg.state_dir).new_code()
    args = argparse.Namespace(server=url, code=code, name="desk", fingerprint="0000 0000", yes=False)
    assert cmd_pair(args) == 1
    assert "does NOT match" in capsys.readouterr().err
    assert not ClientConfig.load().server


# ------------------------------------------------------------------ the server on this computer
def _listening_on(server):
    """The server's config.toml names the port the test server really uses."""
    text = server.cfg.config_path.read_text()
    server.cfg.config_path.write_text(re.sub(r"(?m)^port\s*=.*$", f"port = {server.port}", text))
    return server.cfg.state_dir


def test_a_client_on_the_servers_computer_pairs_with_no_code(server, client_dir):
    state = _listening_on(server)
    paired = pair_on_this_machine(ClientConfig.load(), state, wait_s=0)
    assert paired.server == f"https://127.0.0.1:{server.port}"
    saved = ClientConfig.load()
    assert Server(saved.server, saved.load_token(), saved.cert_path.read_text()).status()["device"] == saved.device


def test_with_no_server_on_this_computer_nothing_happens(client_dir, tmp_path):
    assert pair_on_this_machine(ClientConfig.load(), tmp_path / "no-server", wait_s=0) is None
    assert not ClientConfig.load().server


def test_a_server_installed_here_but_not_running_isnt_paired_with(server, client_dir):
    state = _listening_on(server)
    server.stop()
    assert pair_on_this_machine(ClientConfig.load(), state, wait_s=0) is None
    assert not ClientConfig.load().server


def test_something_else_on_the_servers_port_isnt_trusted(server, client_dir, tmp_path):
    state = _listening_on(server)
    other, _ = ensure_cert(tmp_path / "other")  # the certificate on file isn't the one answering
    (state / "tls" / "cert.pem").write_text(other.read_text())
    assert pair_on_this_machine(ClientConfig.load(), state, wait_s=0) is None
    assert not ClientConfig.load().server
    assert not (state / "pairing.json").exists()  # no code was made


def test_mymind_client_pair_with_nothing_else_pairs_with_this_computer(server, client_dir, monkeypatch, capsys):
    monkeypatch.setenv("MYMIND_STATE", str(_listening_on(server)))
    assert cmd_pair(argparse.Namespace(server=None, code=None, name="desk", fingerprint=None, yes=False)) == 0
    assert "server on this computer" in capsys.readouterr().out
    assert ClientConfig.load().device == "desk"


# ------------------------------------------------------------------ "Just this computer" on the page
class StartsServer:
    """Start-at-login, as far as a test can tell: it starts the server it's asked to (dummy speech, no models)."""

    def __init__(self):
        self.running = []

    def install(self, job):
        cfg = Config.load(Path(job.argv[job.argv.index("--state") + 1]))
        cfg.stt, cfg.tts = SttConfig(backend="dummy"), TtsConfig(backend="dummy")
        cfg.llm, cfg.embedding = LlmConfig(backend="none"), EmbedConfig(backend="none")
        server = TlsServer(cfg)
        _listening_on(server)
        self.running.append(server.start())

    def stop(self):
        for s in self.running:
            s.stop()


class StartsNothing:
    def install(self, job):
        pass


def _here_page(cfg, here):
    page = PairingPage(cfg, here=here).start()
    return page, httpx.Client(base_url=f"http://{page.address}")


def test_just_this_computer_pairs_with_the_server_here(server, client_dir):
    cfg = ClientConfig.load()
    page, browser = _here_page(cfg, ThisComputer(cfg, _listening_on(server)))
    try:
        r = _step(browser, page, "here")
        assert r.json()["server"] == f"https://127.0.0.1:{server.port}"
        assert page.done.is_set()
    finally:
        page.close()


def test_just_this_computer_sets_up_a_server_here_when_there_is_none(client_dir, tmp_path):
    cfg = ClientConfig.load()
    system = StartsServer()
    here = ThisComputer(cfg, tmp_path / "state", autostart=system, vault=tmp_path / "vault", wait_s=15)
    page, browser = _here_page(cfg, here)
    try:
        assert "Setting up MyMind" in _step(browser, page, "here").json()["waiting"]
        assert wait_for(lambda: "server" in _step(browser, page, "state").json(), 20)
        server = Config.load(tmp_path / "state")
        assert server.host == "127.0.0.1"  # one machine: not reachable from the network
        assert (tmp_path / "vault" / ".git").exists()
        assert ClientConfig.load().server == system.running[0].url
    finally:
        page.close()
        system.stop()


def test_just_this_computer_says_how_when_only_the_client_is_installed(client_dir, tmp_path):
    cfg = ClientConfig.load()
    here = ThisComputer(cfg, tmp_path / "state", autostart=StartsNothing(), can_run_server=lambda: False)
    page, browser = _here_page(cfg, here)
    try:
        r = _step(browser, page, "here")
        assert r.status_code == 400
        assert "only the client" in r.json()["error"]
        assert not (tmp_path / "state").exists()
    finally:
        page.close()


def test_a_server_that_doesnt_start_is_reported_with_its_log(client_dir, tmp_path):
    cfg = ClientConfig.load()
    here = ThisComputer(cfg, tmp_path / "state", autostart=StartsNothing(), vault=tmp_path / "vault", wait_s=0.2)
    page, browser = _here_page(cfg, here)
    try:
        _step(browser, page, "here")
        assert wait_for(lambda: "problem" in _step(browser, page, "state").json(), 10)
        assert "server.log" in _step(browser, page, "state").json()["problem"]
    finally:
        page.close()


def test_the_page_notices_when_the_client_paired_by_itself_meanwhile(server, client_dir):
    cfg = ClientConfig.load()
    page, browser = _here_page(cfg, ThisComputer(cfg))
    try:
        assert _step(browser, page, "state").json() == {}
        pair_on_this_machine(cfg, _listening_on(server), wait_s=0)  # what the client does in the background
        assert _step(browser, page, "state").json()["server"] == server.url
        assert page.done.is_set()
    finally:
        page.close()
