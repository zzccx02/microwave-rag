"""Reciprocal Rank Fusion for combining multiple retrieval result lists."""
from __future__ import annotations
from typing import Sequence


def rrf_fuse(
    *result_lists: Sequence[tuple[str, float, dict]],
    k: int = 60,
    weights: Sequence[float] | None = None,
    top_k: int | None = None,
) -> list[tuple[str, float, dict]]:
    """Combine several ranked result lists using Reciprocal Rank Fusion.

    Args:
        result_lists: each is a list of (chunk_id, original_score, payload).
            Original scores are NOT used by RRF — only the rank within each list.
        k: RRF constant (default 60 per the original paper).
        weights: per-list multipliers; defaults to 1.0 for all.
        top_k: cap returned items.

    Returns: (chunk_id, fused_score, payload) sorted by fused score desc.
        First-seen payload wins on duplicates.
    """
    if not result_lists:
        return []
    if weights is None:
        weights = [1.0] * len(result_lists)
    elif len(weights) != len(result_lists):
        raise ValueError(
            f"weights length {len(weights)} != lists count {len(result_lists)}"
        )

    fused: dict[str, list] = {}  # cid -> [score, payload]
    for lst, w in zip(result_lists, weights):
        for rank, (cid, _orig_score, payload) in enumerate(lst):
            contribution = w / (k + rank)
            if cid in fused:
                fused[cid][0] += contribution
            else:
                fused[cid] = [contribution, payload]

    items = [(cid, score, payload) for cid, (score, payload) in fused.items()]
    items.sort(key=lambda x: x[1], reverse=True)
    if top_k is not None:
        items = items[:top_k]
    return items
