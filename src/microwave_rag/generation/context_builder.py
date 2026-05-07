from __future__ import annotations
from typing import Any, Iterable

from microwave_rag.utils.tokenizer import TokenizerLike, count_tokens


def _section_sort_key(path: list[str]) -> tuple:
    """Tuple of path components for stable lexicographic-by-path ordering."""
    return tuple(path)


class ContextBuilder:
    """Assembles the model-facing context block from retrieved chunks.

    Strategy:
      1. For each retrieved child chunk, try to upgrade to its parent chunk
         (parent has more context, less fragmentation). Only upgrade if the
         parent fits within the token budget.
      2. Scan formulas_referenced across selected units; pull in any missing
         ones via formula_index reverse lookup (cap: 2 extra).
      3. Sort units by section_path.
      4. Concatenate with section headers and chunk-id markers for citation.
    """

    def __init__(
        self,
        *,
        parents_by_id: dict[str, dict],
        chunks_by_id: dict[str, dict],
        formula_index: dict[str, dict],
        tokenizer: TokenizerLike,
        max_tokens: int = 8000,
        max_extra_formulas: int = 2,
    ) -> None:
        self.parents_by_id = parents_by_id
        self.chunks_by_id = chunks_by_id
        self.formula_index = formula_index
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.max_extra_formulas = max_extra_formulas

    def build(
        self, retrieved: list[tuple[str, float, dict]]
    ) -> dict[str, Any]:
        used_ids: set[str] = set()
        units: list[dict] = []  # each: {kind: 'parent'|'child', id, content, section_path, source_chunk_id}
        budget = self.max_tokens

        # Pass 1: upgrade child -> parent where it fits
        for cid, _score, child in retrieved:
            parent_id = child.get("parent_id")
            parent = self.parents_by_id.get(parent_id) if parent_id else None
            if parent and parent_id not in used_ids:
                p_tokens = count_tokens(parent["content"], self.tokenizer)
                if p_tokens <= budget:
                    units.append({
                        "kind": "parent",
                        "id": parent_id,
                        "content": parent["content"],
                        "section_path": parent.get("section_path", child.get("section_path", [])),
                        "source_chunk_id": cid,
                        "tokens": p_tokens,
                    })
                    used_ids.add(parent_id)
                    budget -= p_tokens
                    continue
            # Fall back to the child itself
            if cid not in used_ids:
                c_tokens = count_tokens(child["content"], self.tokenizer)
                if c_tokens <= budget:
                    units.append({
                        "kind": "child",
                        "id": cid,
                        "content": child["content"],
                        "section_path": child.get("section_path", []),
                        "source_chunk_id": cid,
                        "tokens": c_tokens,
                    })
                    used_ids.add(cid)
                    budget -= c_tokens

        # Pass 2: pull in missing referenced formulas (≤ max_extra_formulas)
        referenced: list[str] = []
        for u in units:
            child_meta = self.chunks_by_id.get(u["source_chunk_id"], {})
            for fid in child_meta.get("formulas_referenced", []):
                if fid not in referenced:
                    referenced.append(fid)

        contained: set[str] = set()
        for u in units:
            child_meta = self.chunks_by_id.get(u["source_chunk_id"], {})
            for fid in child_meta.get("formulas_contained", []):
                contained.add(fid)

        extras_added = 0
        for fid in referenced:
            if extras_added >= self.max_extra_formulas:
                break
            if fid in contained:
                continue
            entry = self.formula_index.get(fid)
            if not entry:
                continue
            target_chunk = self.chunks_by_id.get(entry["chunk_id"])
            if not target_chunk:
                continue
            t_tokens = count_tokens(target_chunk["content"], self.tokenizer)
            if t_tokens > budget:
                continue
            units.append({
                "kind": "formula_extra",
                "id": entry["chunk_id"],
                "content": target_chunk["content"],
                "section_path": target_chunk.get("section_path", []),
                "source_chunk_id": entry["chunk_id"],
                "tokens": t_tokens,
            })
            budget -= t_tokens
            extras_added += 1
            contained.add(fid)

        # Pass 3: stable sort by section path
        units.sort(key=lambda u: _section_sort_key(u["section_path"]))

        # Pass 4: render
        parts: list[str] = []
        provenance: list[dict] = []
        for u in units:
            header = " > ".join(u["section_path"])
            tag = ""
            if u["kind"] == "formula_extra":
                tag = "[补充公式] "
            parts.append(f"### {tag}{header}\n[chunk: {u['source_chunk_id']}]\n{u['content']}")
            provenance.append({
                "kind": u["kind"],
                "chunk_id": u["source_chunk_id"],
                "unit_id": u["id"],
                "section_path": u["section_path"],
                "source_chunk_id": u["source_chunk_id"],
                "tokens": u["tokens"],
            })

        return {
            "text": "\n\n".join(parts),
            "provenance": provenance,
            "tokens_used": self.max_tokens - budget,
            "tokens_budget": self.max_tokens,
        }
