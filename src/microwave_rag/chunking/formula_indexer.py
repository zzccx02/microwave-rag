from __future__ import annotations
from typing import Iterable
from microwave_rag.chunking.schema import FinalChild


def build_formula_index(
    children: Iterable[FinalChild],
) -> dict[str, dict]:
    """Returns: {formula_id: {chunk_id, parent_id, duplicates: [...]}}"""
    idx: dict[str, dict] = {}
    for c in children:
        for fid in c.formulas_contained:
            entry = idx.get(fid)
            if entry is None:
                idx[fid] = {
                    "chunk_id": c.id,
                    "parent_id": c.parent_id,
                    "duplicates": [],
                }
            else:
                entry["duplicates"].append(c.id)
    return idx
