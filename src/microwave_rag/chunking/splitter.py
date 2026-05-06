from __future__ import annotations
from dataclasses import dataclass, field
from typing import Iterable
import regex as re

from microwave_rag.chunking.segments import Segment, SegmentKind
from microwave_rag.utils.tokenizer import count_tokens, TokenizerLike


# CJK + ASCII sentence terminators; keep terminator with the sentence.
_SENT_END_RE = re.compile(r"(?<=[。！？!?；;])(?!$)|(?<=\.)(?=\s)")


@dataclass
class ChildChunk:
    text: str
    token_count: int
    formula_ids: list[str] = field(default_factory=list)
    referenced_prev_formula_ids: list[str] = field(default_factory=list)


def _split_into_sentences(text: str) -> list[str]:
    parts = _SENT_END_RE.split(text)
    return [p for p in parts if p.strip()]


def _starts_with_glue(sentence: str, glue_phrases: Iterable[str]) -> bool:
    s = sentence.lstrip()
    return any(s.startswith(g) for g in glue_phrases)


def _flatten_units(segments: list[Segment]) -> list[dict]:
    """Convert segments into a flat list of 'units' (sentence or atom)."""
    units: list[dict] = []
    for seg in segments:
        if seg.kind == SegmentKind.TEXT:
            for sent in _split_into_sentences(seg.text):
                units.append({"kind": "sentence", "text": sent, "atom": False})
        else:
            units.append({
                "kind": seg.kind.value,
                "text": seg.text,
                "atom": True,
                "formula_id": seg.formula_id if seg.kind == SegmentKind.FORMULA else None,
            })
    return units


def _bind_glue(units: list[dict], glue_phrases: list[str]) -> list[list[dict]]:
    """Group consecutive units where a sentence starts with a glue phrase
    and binds to its predecessor. Each group is an indivisible run."""
    groups: list[list[dict]] = []
    for u in units:
        if (
            groups
            and u["kind"] == "sentence"
            and _starts_with_glue(u["text"], glue_phrases)
        ):
            groups[-1].append(u)
        else:
            groups.append([u])
    return groups


def _group_token_count(group: list[dict], tokenizer: TokenizerLike) -> int:
    return sum(count_tokens(u["text"], tokenizer) for u in group)


def split_into_chunks(
    segments: list[Segment],
    *,
    tokenizer: TokenizerLike,
    target_tokens: int = 800,
    max_tokens: int = 1500,
    min_tokens: int = 400,
    overlap_sentences: int = 1,
    glue_phrases: list[str] | None = None,
) -> list[ChildChunk]:
    glue_phrases = glue_phrases or []
    units = _flatten_units(segments)
    groups = _bind_glue(units, glue_phrases)

    chunks: list[ChildChunk] = []
    current: list[dict] = []
    current_tokens = 0
    last_chunk_formula_ids: list[str] = []

    def flush_with_overlap(carry_overlap: bool) -> None:
        nonlocal current, current_tokens, last_chunk_formula_ids
        if not current:
            return
        text = "".join(u["text"] for u in current)
        ids = [u["formula_id"] for u in current if u.get("formula_id")]
        prev_marker = ""
        if last_chunk_formula_ids:
            prev_marker = f"<!--prev-formulas:{','.join(last_chunk_formula_ids)}-->\n"
        chunks.append(ChildChunk(
            text=prev_marker + text,
            token_count=current_tokens,
            formula_ids=ids,
            referenced_prev_formula_ids=list(last_chunk_formula_ids),
        ))
        last_chunk_formula_ids = ids
        # Carry overlap: last N sentences from current
        if carry_overlap and overlap_sentences > 0:
            sents = [u for u in current if u["kind"] == "sentence"]
            carry = sents[-overlap_sentences:]
            current = list(carry)
            current_tokens = _group_token_count(current, tokenizer)
        else:
            current = []
            current_tokens = 0

    for group in groups:
        g_tokens = _group_token_count(group, tokenizer)
        # If a single group exceeds max (e.g., huge formula), still include it as own chunk.
        if g_tokens > max_tokens and not current:
            current = list(group)
            current_tokens = g_tokens
            flush_with_overlap(carry_overlap=False)
            continue
        if current_tokens + g_tokens > max_tokens:
            flush_with_overlap(carry_overlap=True)
        current.extend(group)
        current_tokens += g_tokens
        if current_tokens >= target_tokens:
            flush_with_overlap(carry_overlap=True)

    if current:
        # Merge tiny tail into previous chunk if below min_tokens
        if chunks and current_tokens < min_tokens:
            tail_text = "".join(u["text"] for u in current)
            tail_ids = [u["formula_id"] for u in current if u.get("formula_id")]
            chunks[-1] = ChildChunk(
                text=chunks[-1].text + tail_text,
                token_count=chunks[-1].token_count + current_tokens,
                formula_ids=chunks[-1].formula_ids + tail_ids,
                referenced_prev_formula_ids=chunks[-1].referenced_prev_formula_ids,
            )
        else:
            flush_with_overlap(carry_overlap=False)

    return chunks
