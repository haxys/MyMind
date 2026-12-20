"""Showing what the server found: the ranked cards behind an answer, with how close each was by meaning."""

from __future__ import annotations

from typing import Any


def match_lines(matches: list[dict[str, Any]]) -> list[str]:
    """One line per card, best first: rank, similarity, date, title, and which search found it."""
    lines = []
    for rank, m in enumerate(matches, 1):
        sim = m.get("similarity")
        score = f"{sim:.0%}" if isinstance(sim, (int, float)) else "–"
        by = " + ".join(m.get("found_by") or ())
        lines.append(f"  {rank}. {score:>4}  {m.get('date') or '':<10}  {m.get('title', '')}  [{by}]")
    return lines
