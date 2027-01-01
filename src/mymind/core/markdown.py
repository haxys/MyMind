"""Card <-> markdown with YAML frontmatter and [[wikilinks]] (Obsidian-compatible).

Parsing is tolerant: people edit these files by hand. Rendering is used for cards the system creates.
"""

from __future__ import annotations

import hashlib
import re
from datetime import date, datetime
from typing import Any

import yaml

from .card import DONE, Card, Link, LinkKind

WIKILINK_RE = re.compile(r"\[\[([^\]\|#]+)(?:#[^\]\|]*)?(?:\|[^\]]*)?\]\]")
# "- [[Target]]: reason", "- [[Target]] — reason", "* [[Target]]"
LINK_LINE_RE = re.compile(r"^\s*[-*+]\s*\[\[([^\]\|#]+)(?:#[^\]\|]*)?(?:\|([^\]]*))?\]\]\s*(?:[:—–-]\s*(.*))?$")
# a wikilink's page, and the text shown for it if given: "[[Page#Heading|shown]]"
SHOWN_LINK_RE = re.compile(r"\[\[([^\]\|#]+)(?:#[^\]\|]*)?(?:\|([^\]]*))?\]\]")
FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*(?:\n|\Z)", re.DOTALL)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")

LINKS_HEADING = "links"
RAW_HEADING = "raw capture"


def unlink(text: str) -> str:
    """Wikilinks as plain words, for saying aloud: "[[Page|shown]]" -> "shown", "[[Page#Heading]]" -> "Page"."""
    return SHOWN_LINK_RE.sub(lambda m: (m.group(2) or m.group(1)).strip(), text)


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    text = text.replace("\r\n", "\n")
    m = FRONTMATTER_RE.match(text)
    if not m:
        return {}, text
    try:
        meta = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError:
        meta = {}
    return (meta if isinstance(meta, dict) else {}), text[m.end() :]


def _sections(body: str) -> tuple[str | None, str, dict[str, str], dict[str, str]]:
    """(title from the first H1, text before the first H2, {lowercased H2 heading: content},
    {lowercased H2 heading: the heading as written})."""
    title: str | None = None
    preamble: list[str] = []
    sections: dict[str, list[str]] = {}
    headings: dict[str, str] = {}
    current = preamble
    in_fence = False
    for line in body.split("\n"):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        m = None if in_fence else HEADING_RE.match(line)
        level = len(m.group(1)) if m else 0
        if m and level == 1 and title is None and not sections:
            title = m.group(2).strip()
        elif m and level == 2:
            headings.setdefault(m.group(2).strip().lower(), m.group(2).strip())
            current = sections.setdefault(m.group(2).strip().lower(), [])
        else:
            current.append(line)
    content = {k: "\n".join(v).strip() for k, v in sections.items()}
    return title, "\n".join(preamble).strip(), content, headings


def _unquote(block: str) -> str:
    lines = []
    for line in block.split("\n"):
        stripped = line.lstrip()
        if stripped.startswith(">"):
            stripped = stripped[1:]
            line = stripped.removeprefix(" ")  # noqa: PLW2901 - the line, unwrapped, is what's kept
        lines.append(line)
    return "\n".join(lines).strip()


def _links(sections: dict[str, str], preamble: str) -> list[Link]:
    links: list[Link] = []
    seen: set[str] = set()
    for line in sections.get(LINKS_HEADING, "").split("\n"):
        if m := LINK_LINE_RE.match(line):
            target = m.group(1).strip()
            shown, reason = ((m.group(i) or "").strip() or None for i in (2, 3))
            links.append(Link(target, reason, LinkKind.EXPLICIT, shown))
            seen.add(target.lower())
    others = [preamble, *(v for k, v in sections.items() if k != LINKS_HEADING)]
    for text in others:
        for m in WIKILINK_RE.finditer(text):
            target = m.group(1).strip()
            if target.lower() not in seen:
                seen.add(target.lower())
                links.append(Link(target, None, LinkKind.MENTION))
    return links


def _link_notes(section: str) -> str:
    """What is written under "## Links" besides links to notes: a web address, a remark."""
    return "\n".join(line for line in section.split("\n") if line.strip() and not LINK_LINE_RE.match(line))


def parse_card(text: str, fallback_title: str = "") -> Card:
    meta, body = split_frontmatter(text)
    title, preamble, sections, headings = _sections(body)
    extra = "\n\n".join(
        f"## {headings[k]}\n{v}".rstrip() for k, v in sections.items() if k not in (LINKS_HEADING, RAW_HEADING)
    )
    return Card(
        meta=meta,
        title=title or str(meta.get("title") or fallback_title),
        summary=preamble,
        raw=_unquote(sections.get(RAW_HEADING, "")),
        links=_links(sections, preamble),
        extra=extra,
        link_notes=_link_notes(sections.get(LINKS_HEADING, "")),
    )


def _yaml_value(value: Any) -> Any:
    return value.isoformat() if isinstance(value, (datetime, date)) else value


class _Header(dict[str, Any]):
    """A frontmatter mapping: one field a line, however short."""


class _HeaderDumper(yaml.SafeDumper):
    """Writes an empty field as Obsidian does, with nothing after the colon."""


def _represent_header(dumper: yaml.SafeDumper, header: _Header) -> yaml.Node:
    node = dumper.represent_dict(header.items())
    node.flow_style = False
    return node


_HeaderDumper.add_representer(_Header, _represent_header)
_HeaderDumper.add_representer(type(None), lambda d, _: d.represent_scalar("tag:yaml.org,2002:null", ""))


def render_frontmatter(meta: dict[str, Any]) -> str:
    """Fields with no value are left out, except `done`: empty, it says that a task is still to do."""
    clean = _Header({k: _yaml_value(v) for k, v in meta.items() if v is not None or k == DONE})
    dumped = yaml.dump(
        clean, Dumper=_HeaderDumper, sort_keys=False, allow_unicode=True, default_flow_style=None, width=1000
    )
    return f"---\n{dumped}---\n"


def render_card(card: Card) -> str:
    parts = [render_frontmatter(card.meta), f"# {card.title}\n"]
    if card.summary.strip():
        parts.append(f"\n{card.summary.strip()}\n")
    if card.extra.strip():  # sections of your own, as you wrote them
        parts.append(f"\n{card.extra.strip()}\n")
    explicit = [ln for ln in card.links if ln.kind == LinkKind.EXPLICIT]
    if explicit or card.link_notes:
        parts.append("\n## Links\n")
        for ln in explicit:
            shown = f"|{ln.shown}" if ln.shown else ""
            parts.append(f"- [[{ln.target}{shown}]]" + (f": {ln.reason}" if ln.reason else "") + "\n")
        parts += [f"{card.link_notes}\n"] if card.link_notes else []
    if card.raw.strip():
        quoted = "\n".join(f"> {line}" if line else ">" for line in card.raw.strip().split("\n"))
        parts.append(f"\n## Raw capture\n{quoted}\n")
    return "".join(parts)
