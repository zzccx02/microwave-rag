from __future__ import annotations
from dataclasses import dataclass, field
import hashlib
import regex as re

from microwave_rag.preprocessing.structure_parser import SectionNode
from microwave_rag.chunking.segments import parse_segments
from microwave_rag.chunking.splitter import split_into_chunks, ChildChunk as _RawChild
from microwave_rag.utils.tokenizer import TokenizerLike, count_tokens


_REF_RE = re.compile(r"[\(（]\s*([0-9A-Za-z]+(?:[.\-][0-9A-Za-z]+)+)\s*[\)）]")


@dataclass
class ParentChunk:
    id: str
    section_path: list[str]
    content: str
    char_range: tuple[int, int]
    token_count: int


@dataclass
class FinalChild:
    id: str
    parent_id: str
    section_path: list[str]
    content: str
    context_summary: str
    formulas_contained: list[str]
    formulas_referenced: list[str]
    referenced_prev_formula_ids: list[str]
    char_range: tuple[int, int]
    token_count: int


def _slug(path: list[str]) -> str:
    raw = " > ".join(path).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:10]


def _leaves(sections: list[SectionNode]) -> list[SectionNode]:
    out: list[SectionNode] = []

    def walk(n: SectionNode) -> None:
        if not n.children:
            out.append(n)
        else:
            for c in n.children:
                walk(c)

    for r in sections:
        walk(r)
    return out


def _effective_leaves(sections: list[SectionNode], md: str) -> list[tuple[SectionNode, str]]:
    """Yield (node, suffix) pairs for chunking-eligible sections.

    For each section node, returns:
      - (node, "") if node is a leaf (no children)
      - (pseudo_node, ".intro") for a non-leaf node IFF it has non-trivial
        text content between its heading line and its first child's start
      - Recurses into children regardless

    The suffix is appended to the parent_id slug so pseudo-leaves don't
    collide with their child-leaves' ids.
    """
    out: list[tuple[SectionNode, str]] = []

    def has_intro(n: SectionNode) -> bool:
        if not n.children:
            return False
        first_child_start = n.children[0].char_range[0]
        intro = md[n.char_range[0]:first_child_start]
        # Strip the heading line itself
        nl = intro.find("\n")
        body = intro[nl + 1:] if nl >= 0 else ""
        return bool(body.strip())

    def walk(n: SectionNode) -> None:
        if not n.children:
            out.append((n, ""))
            return
        if has_intro(n):
            first_child_start = n.children[0].char_range[0]
            pseudo = SectionNode(
                title=n.title,
                level=n.level,
                char_range=(n.char_range[0], first_child_start),
                children=[],
                parent=n.parent,
            )
            out.append((pseudo, ".intro"))
        for c in n.children:
            walk(c)

    for r in sections:
        walk(r)
    return out


def _extract_referenced(text: str) -> list[str]:
    seen: list[str] = []
    for m in _REF_RE.finditer(text):
        ref = m.group(1)
        if ref not in seen:
            seen.append(ref)
    return seen


def build_chunks(
    *,
    md: str,
    sections: list[SectionNode],
    tokenizer: TokenizerLike,
    target_tokens: int = 800,
    max_tokens: int = 1500,
    min_tokens: int = 400,
    overlap_sentences: int = 1,
    glue_phrases: list[str] | None = None,
) -> tuple[list[ParentChunk], list[FinalChild]]:
    parents: list[ParentChunk] = []
    children: list[FinalChild] = []

    for leaf, suffix in _effective_leaves(sections, md):
        body = md[leaf.char_range[0] : leaf.char_range[1]]
        path = leaf.path
        slug = _slug(path) + suffix
        parent_id = f"parent.{slug}"
        parents.append(ParentChunk(
            id=parent_id,
            section_path=path,
            content=body,
            char_range=leaf.char_range,
            token_count=count_tokens(body, tokenizer),
        ))

        segs = parse_segments(body)
        raw_children = split_into_chunks(
            segs,
            tokenizer=tokenizer,
            target_tokens=target_tokens,
            max_tokens=max_tokens,
            min_tokens=min_tokens,
            overlap_sentences=overlap_sentences,
            glue_phrases=glue_phrases or [],
        )
        for i, rc in enumerate(raw_children):
            cid = f"child.{slug}.{i:03d}"
            children.append(FinalChild(
                id=cid,
                parent_id=parent_id,
                section_path=path,
                content=rc.text,
                context_summary="",  # filled in Task 14
                formulas_contained=list(rc.formula_ids),
                formulas_referenced=_extract_referenced(rc.text),
                referenced_prev_formula_ids=list(rc.referenced_prev_formula_ids),
                char_range=leaf.char_range,  # placeholder; refined elsewhere if needed
                token_count=rc.token_count,
            ))

    return parents, children
