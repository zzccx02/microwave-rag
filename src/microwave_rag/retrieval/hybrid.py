from __future__ import annotations
from microwave_rag.retrieval.dense import DenseRetriever
from microwave_rag.retrieval.sparse import SparseRetriever
from microwave_rag.retrieval.graph import GraphRetriever
from microwave_rag.retrieval.reranker_client import RerankerClient
from microwave_rag.retrieval.rrf import rrf_fuse


def _make_rerank_text(payload: dict) -> str:
    summary = (payload.get("context_summary") or "").strip()
    content = payload.get("content") or ""
    if summary:
        return f"{summary}\n\n{content}"
    return content


class HybridRetriever:
    def __init__(
        self,
        *,
        dense: DenseRetriever,
        sparse: SparseRetriever,
        graph: GraphRetriever | None = None,
        reranker: RerankerClient | None = None,
        dense_top_k: int = 30,
        sparse_top_k: int = 30,
        graph_top_k: int = 20,
        rrf_k: int = 60,
        weights: tuple[float, float, float] = (1.0, 0.8, 0.6),
        rerank_pool: int = 50,
        rerank_top_n: int = 8,
    ) -> None:
        self.dense = dense
        self.sparse = sparse
        self.graph = graph
        self.reranker = reranker
        self.dense_top_k = dense_top_k
        self.sparse_top_k = sparse_top_k
        self.graph_top_k = graph_top_k
        self.rrf_k = rrf_k
        self.weights = weights
        self.rerank_pool = rerank_pool
        self.rerank_top_n = rerank_top_n

    def search(self, query: str) -> list[tuple[str, float, dict]]:
        d = self.dense.search(query, top_k=self.dense_top_k)
        s = self.sparse.search(query, top_k=self.sparse_top_k)
        g = self.graph.search(query, top_k=self.graph_top_k) if self.graph is not None else []

        if g:
            fused = rrf_fuse(d, s, g, k=self.rrf_k, weights=self.weights, top_k=self.rerank_pool)
        else:
            fused = rrf_fuse(d, s, k=self.rrf_k, weights=self.weights[:2], top_k=self.rerank_pool)

        if self.reranker is None or not fused:
            return fused[: self.rerank_top_n]

        candidates = [_make_rerank_text(p) for _, _, p in fused]
        ranked = self.reranker.rerank(query, candidates, top_n=self.rerank_top_n)

        out: list[tuple[str, float, dict]] = []
        for idx, score in ranked:
            cid, _fused_score, payload = fused[idx]
            out.append((cid, float(score), payload))
        return out
