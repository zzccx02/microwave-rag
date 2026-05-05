from __future__ import annotations
from dataclasses import dataclass, field
import regex as re

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)


@dataclass
class SectionNode:
    title: str
    level: int
    char_range: tuple[int, int]
    children: list["SectionNode"] = field(default_factory=list)
    parent: "SectionNode | None" = None

    @property
    def path(self) -> list[str]:
        out: list[str] = []
        node: SectionNode | None = self
        while node is not None:
            out.append(node.title)
            node = node.parent
        return list(reversed(out))


def parse_structure(md: str) -> list[SectionNode]:
    headings: list[tuple[int, int, str, int]] = []  # (level, start, title, end_marker_pos)
    for m in _HEADING_RE.finditer(md):
        level = len(m.group(1))
        title = m.group(2).strip()
        headings.append((level, m.start(), title, m.end()))

    if not headings:
        return []

    nodes: list[SectionNode] = []
    for i, (level, start, title, _) in enumerate(headings):
        end = headings[i + 1][1] if i + 1 < len(headings) else len(md)
        nodes.append(SectionNode(title=title, level=level, char_range=(start, end)))

    # Build tree
    roots: list[SectionNode] = []
    stack: list[SectionNode] = []
    for n in nodes:
        while stack and stack[-1].level >= n.level:
            stack.pop()
        if stack:
            stack[-1].children.append(n)
            n.parent = stack[-1]
        else:
            roots.append(n)
        stack.append(n)

    # Adjust char_range so a parent ends at its last descendant's end
    def fix_range(node: SectionNode) -> None:
        for c in node.children:
            fix_range(c)
        if node.children:
            node.char_range = (node.char_range[0], node.children[-1].char_range[1])

    for r in roots:
        fix_range(r)
    if roots:
        roots[0] = SectionNode(
            title=roots[0].title,
            level=roots[0].level,
            char_range=(0, roots[-1].char_range[1]),
            children=roots[0].children,
        )
        # Re-link parents on first root after replacement
        for c in roots[0].children:
            c.parent = roots[0]
    return roots
