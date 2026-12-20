import pytest

from mymind.server.auth import Devices, PairingError


def test_pairing_flow(tmp_path):
    d = Devices(tmp_path)
    with pytest.raises(PairingError):
        d.redeem("123456", "laptop")  # no code active
    code = d.new_code()
    token = d.redeem(code, "laptop")
    assert d.verify(token) == "laptop"
    assert d.verify("nope") is None
    with pytest.raises(PairingError):
        d.redeem(code, "other")  # single use
    assert "token_sha256" not in d.list()["laptop"]
    assert token not in (tmp_path / "devices.json").read_text()  # only hashes on disk
    assert d.revoke("laptop")
    assert d.verify(token) is None


def test_too_many_wrong_codes_kill_the_code(tmp_path):
    d = Devices(tmp_path)
    code = d.new_code()
    wrong = "000000" if code != "000000" else "111111"
    for _ in range(4):
        with pytest.raises(PairingError, match="wrong"):
            d.redeem(wrong, "x")
    with pytest.raises(PairingError, match="too many"):
        d.redeem(wrong, "x")
    with pytest.raises(PairingError):
        d.redeem(code, "x")


def test_device_names_are_validated(tmp_path):
    d = Devices(tmp_path)
    d.new_code()
    with pytest.raises(PairingError, match="device name"):
        d.redeem("000000", "../../etc")
