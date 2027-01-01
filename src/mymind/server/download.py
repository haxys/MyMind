"""Downloading a model in the background, then switching to it: minutes long, so the page shows how it goes."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

from ..config import memory_gb
from ..net import this_computer_only
from ..ollama import DownloadError, OpenAICompatModels

log = logging.getLogger(__name__)


class ModelDownload:
    def __init__(
        self,
        wanted: dict[str, tuple[OpenAICompatModels, dict[str, Any]]],
        apply: Callable[[dict[str, dict[str, Any]]], None],
    ):
        """`wanted`: for each section of the settings, where its model is downloaded to and the changes to make then.
        `apply`: tries and makes those changes; raises ValueError if they don't work."""
        self.wanted = wanted
        self.sections = frozenset(wanted)
        self._apply = apply
        self._cancelled = threading.Event()
        self._thread = threading.Thread(target=self._run, name="mymind-model-download", daemon=True)
        self.state = "downloading"  # then trying; then done, failed or cancelled
        self.model = next(iter(wanted.values()))[1]["model"]  # the one being downloaded
        self.message = ""  # how it ended
        self._progress = (0, 0)

    @property
    def running(self) -> bool:
        return self.state in ("downloading", "trying")

    def start(self) -> None:
        self._thread.start()

    def cancel(self) -> None:
        self._cancelled.set()

    def shown(self) -> dict[str, Any]:
        done, total = self._progress
        return {"state": self.state, "model": self.model, "done": done, "total": total, "message": self.message}

    def _run(self) -> None:
        try:
            state, message = self._get_and_apply()
        except DownloadError as e:
            state, message = "failed", str(e)
        except Exception as e:
            log.exception("downloading %s", self.model)
            state, message = "failed", f"{self.model}: {e}"
        log.info("model download %s: %s", state, message)
        self.message = message  # before the state, which says it's there to read
        self.state = state

    def _get_and_apply(self) -> tuple[str, str]:
        for server, values in self.wanted.values():
            self._progress = (0, 0)
            self.model = values["model"]
            if not server.download(self.model, self._moved, self._cancelled.is_set):
                return "cancelled", f"Cancelled the download of {self.model}. What's there is kept if you try again."
        self.state = "trying"
        models = list(dict.fromkeys(values["model"] for _, values in self.wanted.values()))
        try:
            self._apply({section: values for section, (_, values) in self.wanted.items()})
        except ValueError as e:
            unused = "; ".join(f"ollama rm {m}" for m in models)
            return "failed", f"{e}. Nothing was changed. To delete the download: {unused}"
        return "done", " ".join(_in_use(server, values["model"]) for server, values in self.wanted.values())

    def _moved(self, done: int, total: int) -> None:
        self._progress = (done, total)


def _in_use(server: OpenAICompatModels, model: str) -> str:
    """That a model is in use, and the memory it takes: its download size doesn't tell."""
    used = server.memory_used(model)
    if used is None:
        return f"Now using {model}."
    has = memory_gb() if this_computer_only(urlparse(server.base_url).hostname or "") else None
    of = f" of this computer's {has:.0f} GB" if has else ""
    return f"Now using {model}. It takes {used / 1e9:.1f} GB{of} of memory."
