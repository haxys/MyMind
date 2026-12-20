"""Names for files: portable across macOS, Windows and Linux."""

from __future__ import annotations

import re
import unicodedata

_UNSAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def norm_key(name: str) -> str:
    """A name as compared: case and spacing don't matter ("Uncle  John" is "uncle john")."""
    return re.sub(r"\s+", " ", name.strip().lower())


def safe_filename(title: str, max_len: int = 80) -> str:
    """Keep the title readable but drop characters Windows (the strictest) forbids."""
    s = unicodedata.normalize("NFC", title)
    s = _UNSAFE.sub("", s).strip().strip(".")
    s = re.sub(r"\s+", " ", s)
    return s[:max_len].rstrip(" .") or "untitled"


def slugify(title: str, max_len: int = 60) -> str:
    s = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-").lower()
    return s[:max_len].rstrip("-") or "card"
