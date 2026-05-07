# tests/test_hybrid_retriever.py
from unittest.mock import MagicMock
from microwave_rag.retrieval.hybrid import HybridRetriever


def _payload(cid: str) -> dict:
    return {"id": cid, "content": f"content of {cid}"}


def test_runs_all_three_retrievers_and_reranks():
    dense = MagicMock()
    dense.search.return_value = [
        ("c.001", 0.9, _payload("c.001")),
        ("c.002", 0.8, _payload("c.002")),
    ]
    sparse = MagicMock()
    sparse.search.return_value = [
        ("c.002", 0.7, _payload("c.002")),
        ("c.003", 0.6, _payload("c.003")),
    ]
    graph = MagicMock()
    graph.search.return_value = [
        ("c.003", 0.5, _payload("c.003")),
        ("c.004", 0.4, _payload("c.004")),
    ]
    reranker = MagicMock()
    reranker.rerank.return_value = [(2, 0.99), (0, 0.85), (3, 0.4)]

    retriever = HybridRetriever(
        dense=dense, sparse=sparse, graph=graph, reranker=reranker,
        dense_top_k=10, sparse_top_k=10, graph_top_k=10,
        rrf_k=60, weights=(1.0, 0.8, 0.6),
        rerank_pool=10, rerank_top_n=3,
    )
    out = retriever.search("query")

    dense.search.assert_called_once_with("query", top_k=10)
    sparse.search.assert_called_once_with("query", top_k=10)
    graph.search.assert_called_once_with("query", top_k=10)
    reranker.rerank.assert_called_once()

    assert len(out) == 3
    # first reranked has rerank-score 0.99
    assert out[0][1] == 0.99


def test_skips_graph_when_none():
    dense = MagicMock()
    dense.search.return_value = [("c.001", 0.9, _payload("c.001"))]
    sparse = MagicMock()
    sparse.search.return_value = [("c.002", 0.8, _payload("c.002"))]
    reranker = MagicMock()
    reranker.rerank.return_value = [(0, 0.7), (1, 0.5)]

    retriever = HybridRetriever(
        dense=dense, sparse=sparse, graph=None, reranker=reranker,
        rerank_top_n=2,
    )
    out = retriever.search("q")
    assert len(out) == 2


def test_skips_reranker_when_none_uses_rrf_top_n():
    dense = MagicMock()
    dense.search.return_value = [("c.001", 0.9, _payload("c.001"))]
    sparse = MagicMock()
    sparse.search.return_value = [("c.002", 0.8, _payload("c.002"))]
    retriever = HybridRetriever(
        dense=dense, sparse=sparse, graph=None, reranker=None,
        rerank_top_n=5,
    )
    out = retriever.search("q")
    assert len(out) == 2  # only 2 unique chunks


def test_rerank_input_uses_content_with_summary_when_present():
    """Reranker should see context_summary + content, not just content."""
    dense = MagicMock()
    dense.search.return_value = [
        ("c.001", 0.9, {"id": "c.001", "content": "原文", "context_summary": "摘要"}),
    ]
    sparse = MagicMock()
    sparse.search.return_value = []
    reranker = MagicMock()
    reranker.rerank.return_value = [(0, 0.5)]
    retriever = HybridRetriever(
        dense=dense, sparse=sparse, graph=None, reranker=reranker,
        rerank_top_n=1,
    )
    retriever.search("q")
    args, kwargs = reranker.rerank.call_args
    candidates = args[1] if len(args) > 1 else kwargs.get("candidates")
    assert "摘要" in candidates[0]
    assert "原文" in candidates[0]
