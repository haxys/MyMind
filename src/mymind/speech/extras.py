"""Speech backends are optional installs ("extras"); a missing one says how to add it."""

from __future__ import annotations

import platform
from collections.abc import Iterator
from contextlib import contextmanager

# speech-to-text backend: (the module it needs, the extra that installs it), in order of preference
STT_PACKAGES = {
    "mlx": ("mlx_whisper", "stt-mlx"),
    "whispercpp": ("pywhispercpp", "stt-whispercpp"),
    "faster-whisper": ("faster_whisper", "stt-faster"),
    "parakeet": ("parakeet_mlx", "stt-parakeet"),
}


RUN_SETUP_AGAIN = "the setup script again (sh setup.sh, or setup.bat), which installs the one for this computer"
SETUP_WITH = "MYMIND_EXTRAS={extra} sh setup.sh, in MyMind's source folder"  # one the setup script wouldn't choose


def install_command(extra: str) -> str:
    """How to add an extra, without removing the others installed (the client, say)."""
    from ..update import installed_by_uv

    if installed_by_uv():
        return SETUP_WITH.format(extra=extra) if extra == STT_PACKAGES["parakeet"][1] else RUN_SETUP_AGAIN
    return f"uv sync --inexact --extra server --extra {extra}"  # in the source folder


def suggested_stt() -> str:
    """The speech-to-text extra that suits this computer (the setup scripts choose the same)."""
    if platform.system() == "Darwin":
        return "stt-mlx" if platform.machine() == "arm64" else "stt-whispercpp"
    return "stt-faster"


@contextmanager
def installed(extra: str) -> Iterator[None]:
    """Turn a missing package into an error that gives the command to install it."""
    try:
        yield
    except ModuleNotFoundError as e:
        raise RuntimeError(f"{e.name} isn't installed; install it with: {install_command(extra)}") from e
