"""Telling the user why we didn't hear them."""

import pytest

from mymind.client.micdiag import diagnose


@pytest.mark.parametrize("system", ["Windows", "Darwin", "Linux"])
def test_digital_silence_points_at_permissions_and_device(system):
    msg = diagnose(0.0, system)
    assert msg is not None
    assert "silence" in msg
    assert "mymind-client devices" in msg


@pytest.mark.parametrize("system", ["Windows", "Darwin", "Linux"])
def test_silence_mentions_a_mute_key_first(system):
    msg = diagnose(0.0, system) or ""
    assert "mute" in msg.lower()
    assert msg.lower().index("mute") < msg.lower().index("privacy" if system != "Linux" else "app")


def test_windows_silence_names_the_privacy_switch():
    assert "Let desktop apps access your microphone" in (diagnose(0.0, "Windows") or "")


def test_mac_silence_names_the_privacy_pane():
    assert "Privacy & Security" in (diagnose(0.0, "Darwin") or "")


def test_quiet_input_is_flagged_but_not_called_silence():
    msg = diagnose(0.004, "Windows")
    assert msg is not None
    assert "quiet" in msg
    assert "silence" not in msg


def test_normal_speech_is_fine():
    assert diagnose(0.15, "Windows") is None
