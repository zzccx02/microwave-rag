from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
import regex as re


class SegmentKind(str, Enum):
    TEXT = "text"
    FORMULA = "formula"
    TABLE = "table"
    LIST = "list"


@dataclass
class Segment:
    kind: SegmentKind
    text: str
    span: tuple[int, int]
    formula_id: str | None = None


_FORMULA_RE = re.compile(
    r"\$\$.+?\$\$(?:\s*<!--formula-id:([^>]+)-->)?", re.DOTALL
)
_TABLE_RE = re.compile(
    r"(?:^\|[^\n]*\|[ \t]*$\n)+", re.MULTILINE
)
_LIST_RE = re.compile(
    r"(?:^[ \t]*(?:[-*+]|\d+\.)\s+[^\n]+(?:\n|$))+", re.MULTILINE
)


def _collect_atoms(md: str) -> list[Segment]:
    atoms: list[Segment] = []
    for m in _FORMULA_RE.finditer(md):
        atoms.append(Segment(
            kind=SegmentKind.FORMULA,
            text=m.group(0),
            span=(m.start(), m.end()),
            formula_id=m.group(1),
        ))
    for m in _TABLE_RE.finditer(md):
        atoms.append(Segment(
            kind=SegmentKind.TABLE,
            text=m.group(0),
            span=(m.start(), m.end()),
        ))
    for m in _LIST_RE.finditer(md):
        atoms.append(Segment(
            kind=SegmentKind.LIST,
            text=m.group(0),
            span=(m.start(), m.end()),
        ))
    atoms.sort(key=lambda s: s.span[0])
    # Drop overlaps (formula > table > list precedence by sort stability not guaranteed; prefer earlier-discovered formula)
    pruned: list[Segment] = []
    for a in atoms:
        if pruned and a.span[0] < pruned[-1].span[1]:
            continue
        pruned.append(a)
    return pruned


def parse_segments(md: str) -> list[Segment]:
    atoms = _collect_atoms(md)
    out: list[Segment] = []
    cursor = 0
    for atom in atoms:
        if atom.span[0] > cursor:
            text = md[cursor : atom.span[0]]
            stripped = text.strip()
            if stripped:
                # Use stripped span so trailing/leading whitespace is not claimed,
                # ensuring text span ends strictly before next atom span starts.
                lstrip_offset = len(text) - len(text.lstrip())
                rstrip_offset = len(text) - len(text.rstrip())
                span_start = cursor + lstrip_offset
                span_end = atom.span[0] - rstrip_offset
                out.append(Segment(
                    kind=SegmentKind.TEXT,
                    text=stripped,
                    span=(span_start, span_end),
                ))
        out.append(atom)
        cursor = atom.span[1]
    if cursor < len(md):
        text = md[cursor:]
        stripped = text.strip()
        if stripped:
            lstrip_offset = len(text) - len(text.lstrip())
            rstrip_offset = len(text) - len(text.rstrip())
            span_start = cursor + lstrip_offset
            span_end = len(md) - rstrip_offset
            out.append(Segment(
                kind=SegmentKind.TEXT,
                text=stripped,
                span=(span_start, span_end),
            ))
    return out
