"""Why didn't it hear me? Turns a capture's loudest moment into advice the user can act on."""

from __future__ import annotations

SILENT_PEAK = 0.001  # below this the OS is sending (near-)zeros: blocked or wrong device
QUIET_PEAK = 0.01  # speech near a working mic peaks well above this (RMS per 100 ms)

_FIX_SILENCE = {
    "Windows": (
        "Then check Settings › Privacy & security › Microphone: 'Microphone access' and "
        "'Let desktop apps access your microphone' must both be on."
    ),
    "Darwin": "Then check System Settings › Privacy & Security › Microphone for the app or terminal running MyMind.",
}
_FIX_SILENCE_OTHER = "Then check that this app may use the microphone."


def diagnose(peak: float, system: str) -> str | None:
    """Advice for a capture whose loudest 100 ms had this RMS level, or None if it sounded fine."""
    if peak < SILENT_PEAK:
        fix = _FIX_SILENCE.get(system, _FIX_SILENCE_OTHER)
        return (
            "The microphone sent only silence. Is a mic-mute key or switch on? "
            f"{fix} "
            "Also check the right input is used: `mymind-client devices` lists them."
        )
    if peak < QUIET_PEAK:
        return (
            "The microphone is very quiet. Is the right input selected (`mymind-client devices`), "
            "and is its input level turned up?"
        )
    return None
