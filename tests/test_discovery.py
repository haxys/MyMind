"""Finding servers on the network. What our server announces and our client reads back goes over real mDNS on
loopback (both ends are ours); everything that only uses the result gets a fake list of servers instead."""

import copy

import httpx
import pytest

from conftest import TlsServer, wait_for
from mymind.certs import fingerprint
from mymind.client.app import ClientApp, State
from mymind.client.config import ClientConfig
from mymind.client.connection import Server, fetch_server_cert, pair
from mymind.client.pairing_page import PairingPage
from mymind.config import DiscoveryConfig
from mymind.discovery import Announcer, Found, look, pick
from mymind.server.auth import Devices
from mymind.server.tls import ensure_cert

LOOPBACK = ["127.0.0.1"]


@pytest.fixture(scope="session")
def multicast():
    """Real mDNS needs multicast on loopback; some VPNs and locked-down machines block it. Skip, don't fail."""
    try:
        probe = Announcer(1, "0000", "probe", LOOPBACK, name="MyMind multicast probe").start()
    except OSError as e:
        pytest.skip(f"no multicast on loopback here: {e}")
    try:
        if not [f for f in look(1.5, LOOPBACK) if f.name.startswith("MyMind multicast probe")]:
            pytest.skip("no multicast on loopback here: an announcement on 127.0.0.1 wasn't heard")
    finally:
        probe.stop()


def _fingerprint(cfg):
    cert, _ = ensure_cert(cfg.state_dir)
    return fingerprint(cert.read_text())


# ------------------------------------------------------------------ what the server announces, as a client reads it
def test_a_running_server_announces_its_address_and_fingerprint(cfg, multicast):
    announced = TlsServer(cfg, announce=True).start()
    try:
        found = [f for f in look(1.5, LOOPBACK) if f.address == f"127.0.0.1:{announced.port}"]
    finally:
        announced.stop()
    assert len(found) == 1
    assert found[0].name.startswith("MyMind on ")
    assert found[0].fingerprint == _fingerprint(cfg)


@pytest.mark.parametrize(
    "setting", [{"host": "127.0.0.1"}, {"discovery": DiscoveryConfig(announce=False)}], ids=["this-computer", "off"]
)
def test_a_server_for_this_computer_only_or_told_not_to_stays_quiet(cfg, setting, multicast):
    quiet = TlsServer(cfg)
    quiet.cfg.port = quiet.port
    for name, value in setting.items():
        setattr(quiet.cfg, name, value)
    quiet.start()
    try:
        assert not [f for f in look(1.5, LOOPBACK) if f.address.endswith(f":{quiet.port}")]
    finally:
        quiet.stop()


# ------------------------------------------------------------------ using what was found
SERVERS = [
    Found("MyMind on den", "192.168.1.20:8443", "AAAA BBBB CCCC DDDD", "0.1"),
    Found("MyMind on attic", "192.168.1.30:8443", "1234 5678 9ABC DEF0", "0.1"),
]


def test_the_server_a_client_trusts_is_picked_by_its_fingerprint():
    assert pick("1234 5678 9abc def0", SERVERS) == "192.168.1.30:8443"  # however it's written
    assert pick("1234567890ABCDEF", SERVERS) is None


def test_the_setup_page_lists_the_servers_found_and_reaches_the_one_chosen(tls_server, monkeypatch, tmp_path):
    url, cfg = tls_server
    monkeypatch.setenv("MYMIND_CLIENT_DIR", str(tmp_path / "client"))
    here = Found("MyMind on test", url.removeprefix("https://"), _fingerprint(cfg), "0.1")
    page = PairingPage(ClientConfig.load(), look=lambda: [*SERVERS, here]).start()
    try:
        with httpx.Client(base_url=f"http://{page.address}") as browser:
            servers = browser.post("/discover", json={"k": page.secret}).json()["servers"]
            reached = browser.post("/reach", json={"k": page.secret, "server": servers[-1]["address"]}).json()
    finally:
        page.close()
    assert [s["name"] for s in servers] == ["MyMind on den", "MyMind on attic", "MyMind on test"]
    assert reached["fingerprint"] == _fingerprint(cfg)  # the server's real one, to compare with its own display


class Quiet:
    def play(self, audio, sr):
        pass

    def on_idle(self, cb):
        cb()


class NoMic:
    def __init__(self, on_chunk, device=None):
        self.active = False


def test_a_client_follows_its_server_to_a_new_address(cfg, monkeypatch, tmp_path):
    monkeypatch.setenv("MYMIND_CLIENT_DIR", str(tmp_path / "client"))
    old = TlsServer(cfg).start()
    pem = fetch_server_cert(old.url)
    token = pair(old.url, Devices(cfg.state_dir).new_code(), "laptop", pem)
    old.stop()
    moved = TlsServer(copy.copy(cfg)).start()  # the same server at a new address, as after a DHCP change
    network = [Found("MyMind on den", f"127.0.0.1:{moved.port}", fingerprint(pem), "0.1")]
    client_cfg = ClientConfig(server=old.url, device="laptop", check_every_s=0.2, retry_max_s=0.4)
    client_cfg.save_token(token)
    app = ClientApp(client_cfg, token, pem, mic=NoMic, speaker=Quiet(), find_server=lambda fp: pick(fp, network))
    app.watch()
    try:
        assert wait_for(lambda: app.cfg.server == moved.url, 10)
        assert wait_for(lambda: app.state == State.IDLE, 10)
        saved = ClientConfig.load()
        assert saved.server == moved.url  # remembered for the next start
        assert Server(saved.server, saved.load_token(), pem).status()["device"] == "laptop"
    finally:
        app.stop_watching()
        moved.stop()
