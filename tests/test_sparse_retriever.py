# tests/test_sparse_retriever.py
from unittest.mock import MagicMock
from microwave_rag.retrieval.sparse import SparseRetriever


def _result_with_points(points):
    return MagicMock(points=points)


def test_search_qdrant_sparse_only():
    embedder = MagicMock()
    embedder.embed.return_value = {
        "dense": [[0.0]],
        "sparse": [{"1": 0.5, "2": 0.3}],
    }
    fake_hits = [
        MagicMock(id="u1", score=0.7, payload={"id": "c.x.000", "content": "x"}),
    ]
    qclient = MagicMock()
    qclient.query_points.return_value = _result_with_points(fake_hits)

    bm25 = MagicMock()
    bm25.search.return_value = []

    retriever = SparseRetriever(
        qdrant_client=qclient, embedder=embedder, collection="c",
        bm25_index=bm25,
    )
    out = retriever.search("q", top_k=10)
    assert ("c.x.000", 0.7, {"id": "c.x.000", "content": "x"}) in out


def test_merge_qdrant_and_bm25_takes_max_score_per_chunk():
    embedder = MagicMock()
    embedder.embed.return_value = {"dense": [[0.0]], "sparse": [{"1": 0.5}]}

    fake_hits = [
        MagicMock(id="u1", score=0.6, payload={"id": "c.000", "content": "x"}),
        MagicMock(id="u2", score=0.4, payload={"id": "c.001", "content": "y"}),
    ]
    qclient = MagicMock()
    qclient.query_points.return_value = _result_with_points(fake_hits)

    bm25 = MagicMock()
    bm25.search.return_value = [
        ("c.000", 0.9),    # bm25 ranks c.000 higher
        ("c.002", 0.7),    # new chunk only in bm25
    ]

    retriever = SparseRetriever(
        qdrant_client=qclient, embedder=embedder, collection="c",
        bm25_index=bm25, chunks_by_id={"c.002": {"id": "c.002", "content": "z"}},
    )
    out = retriever.search("q", top_k=10)
    ids = [r[0] for r in out]
    assert "c.000" in ids and "c.001" in ids and "c.002" in ids
    # c.000 should appear once with the higher score (max merge)
    c000_score = next(r[1] for r in out if r[0] == "c.000")
    assert c000_score == 0.9


def test_uses_named_sparse_vector():
    """Multi-vector collections need `using="sparse"` to disambiguate."""
    embedder = MagicMock()
    embedder.embed.return_value = {"dense": [[0.0]], "sparse": [{"1": 0.5}]}
    qclient = MagicMock()
    qclient.query_points.return_value = _result_with_points([])
    bm25 = MagicMock()
    bm25.search.return_value = []
    retriever = SparseRetriever(
        qdrant_client=qclient, embedder=embedder, collection="c",
        bm25_index=bm25,
    )
    retriever.search("q", top_k=5)
    kwargs = qclient.query_points.call_args.kwargs
    assert kwargs["using"] == "sparse"


def test_bm25_only_when_qdrant_returns_nothing():
    embedder = MagicMock()
    embedder.embed.return_value = {"dense": [[0.0]], "sparse": [{}]}
    qclient = MagicMock()
    qclient.query_points.return_value = _result_with_points([])
    bm25 = MagicMock()
    bm25.search.return_value = [("c.005", 1.5)]

    retriever = SparseRetriever(
        qdrant_client=qclient, embedder=embedder, collection="c",
        bm25_index=bm25, chunks_by_id={"c.005": {"id": "c.005", "content": "ok"}},
    )
    out = retriever.search("q")
    assert out == [("c.005", 1.5, {"id": "c.005", "content": "ok"})]
