"""A simulated year of notes and the harder question set about it (year.yaml, year_queries.yaml).

Deterministic, like the test vault (seed.py), whose people and places it uses. Counts, last times and lists aren't
written down as answers: they're worked out here from the notes themselves.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from .seed import NOW, PEOPLE, PLACES, PROJECTS, VaultWriter

N_NOTES = 455
_UNTAGGED = 5  # one note in this many


@dataclass(frozen=True)
class YearNote:
    key: str
    group: str
    title: str
    text: str
    type: str
    occurred: date
    said: date
    people: list[str] = field(default_factory=list)
    places: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    done: date | None = None  # for a task: the day it was done; None: still to do


def _load(name: str) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(resources.files("mymind.testdata").joinpath(name).read_text(encoding="utf-8"))
    return data


def _told(groups: dict[str, Any]) -> list[YearNote]:
    """The notes the questions are about, and those that nearly are."""
    notes = []
    for group, shared in groups.items():
        for n, (occurred, title, text, *own) in enumerate(shared["all"], 1):
            about = {**shared, **(own[0] if own else {})}
            notes.append(
                YearNote(
                    key=about.get("key", f"{group}-{n}"),
                    group=group,
                    title=title,
                    text=text,
                    type=about.get("type", "event"),
                    occurred=occurred,
                    said=about.get("said", occurred),
                    people=about.get("who", []),
                    places=about.get("at", []),
                    tags=about.get("tags", []),
                    done=about.get("done"),
                )
            )
    return notes


def _noise(parts: dict[str, Any], n: int, rng: random.Random) -> list[YearNote]:
    """Everyday life, no two notes in the same words."""
    notes: list[YearNote] = []
    said: set[str] = set()
    while len(notes) < n:
        kind = rng.choice(parts["kinds"])
        who, x = rng.choice(parts["people"]), rng.choice(kind["x"])
        title, text = (rng.choice(kind[k]).format(who=who.split()[0], x=x) for k in ("title", "text"))
        if text in said:
            continue
        said.add(text)
        day = NOW - timedelta(days=rng.randint(1, 364))
        notes.append(
            YearNote(
                key=f"noise-{len(notes) + 1}",
                group="noise",
                title=title[0].upper() + title[1:],
                text=text,
                type=kind.get("type", "event"),
                occurred=day,
                said=day,
                people=[who] if who.split()[0] in text else [],
                places=kind.get("places", []),
                tags=kind["tags"],
            )
        )
    return notes


def generate_year(dest: Path, *, overwrite: bool = False) -> dict[str, int]:
    rng = random.Random(42)
    vault = VaultWriter(Path(dest), rng, overwrite=overwrite)
    for folder, kind, items in (
        ("people", "person", PEOPLE),
        ("places", "place", PLACES),
        ("projects", "project", PROJECTS),
    ):
        for name, aliases, _ in items:
            vault.page(folder, kind, name, aliases, "")  # what's on the test vault's pages isn't true of this year

    data = _load("year.yaml")
    told = _told(data["notes"])
    notes = told + _noise(data["noise"], N_NOTES - len(told), rng)
    untagged = set(rng.sample(range(len(notes)), len(notes) // _UNTAGGED))
    for i, note in enumerate(notes):
        vault.note(
            note.key,
            note.title,
            note.text,
            note.text,
            type=note.type,
            occurred=note.occurred,
            said=note.said,
            people=note.people,
            places=note.places,
            tags=[] if i in untagged else note.tags,
            done=note.done,
        )
    return {"people": len(PEOPLE), "places": len(PLACES), "projects": len(PROJECTS), "notes": len(notes)}


def load_year_queries() -> dict[str, Any]:
    """The questions, with `count_of`, `latest_of` and `list_of` turned into what `mymind eval` reads."""
    data = _load("year_queries.yaml")
    told = _told(_load("year.yaml")["notes"])
    return {**data, "queries": [_worked_out(item, told) for item in data["queries"]]}


def _worked_out(item: dict[str, Any], told: list[YearNote]) -> dict[str, Any]:
    item = dict(item)
    since = item.pop("since", date(NOW.year, 1, 1))
    if groups := item.pop("count_of", None):
        counted = [n.key for n in told if n.group in groups and n.occurred >= since]
        return {**item, "expect": counted, "count": len(counted)}
    if groups := item.pop("latest_of", None):
        last = max((n for n in told if n.group in groups), key=lambda n: n.occurred)
        return {**item, "expect": [last.key], "says": _day_said(last.occurred), "kind": "latest"}
    if groups := item.pop("list_of", None):
        return {**item, "expect": [n.key for n in told if n.group in groups]}
    return item


def _day_said(day: date) -> list[str]:
    """The ways an answer may give a day."""
    month, d = f"{day:%B}", day.day
    nth = f"{d}{'th' if 10 < d < 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(d % 10, 'th')}"
    return [f"{month} {d}", f"{d} {month}", f"{nth} {month}", f"{nth} of {month}", day.isoformat()]
