# tests/test_dense_retriever.py
from unittest.mock import MagicMock
from microwave_rag.retrieval.dense import DenseRetriever


def _result_with_points(points):
    """qdrant-client 1.13+ query_points returns an object with .points field."""
    return MagicMock(points=points)


def test_search_calls_embedder_then_qdrant():
    embedder = MagicMock()
    embedder.embed.return_value = {
        "dense": [[0.1] * 4],
        "sparse": [{"1": 0.5}],
    }

    fake_hits = [
        MagicMock(id="uuid-a", score=0.9, payload={"id": "child.x.000", "content": "a"}),
        MagicMock(id="uuid-b", score=0.8, payload={"id": "child.x.001", "content": "b"}),
    ]
    qdrant_client = MagicMock()
    qdrant_client.query_points.return_value = _result_with_points(fake_hits)

    retriever = DenseRetriever(
        qdrant_client=qdrant_client,
        embedder=embedder,
        collection="test_coll",
        dense_dim=4,
    )
    out = retriever.search("query", top_k=10)

    assert out == [
        ("child.x.000", 0.9, {"id": "child.x.000", "content": "a"}),
        ("child.x.001", 0.8, {"id": "child.x.001", "content": "b"}),
    ]
    embedder.embed.assert_called_once()
    qdrant_client.query_points.assert_called_once()
    kwargs = qdrant_client.query_points.call_args.kwargs
    assert kwargs["collection_name"] == "test_coll"
    assert kwargs["limit"] == 10


def test_search_uses_named_dense_vector():
    """Multi-vector collections need `using=<name>` to disambiguate."""
    embedder = MagicMock()
    embedder.embed.return_value = {"dense": [[0.0] * 4], "sparse": [{}]}
    qdrant_client = MagicMock()
    qdrant_client.query_points.return_value = _result_with_points([])
    retriever = DenseRetriever(
        qdrant_client=qdrant_client, embedder=embedder,
        collection="c", dense_dim=4,
    )
    retriever.search("q", top_k=5)
    kwargs = qdrant_client.query_points.call_args.kwargs
    assert kwargs["using"] == "dense"


def test_empty_results():
    embedder = MagicMock()
    embedder.embed.return_value = {"dense": [[0.0] * 4], "sparse": [{}]}
    qdrant_client = MagicMock()
    qdrant_client.query_points.return_value = _result_with_points([])
    retriever = DenseRetriever(
        qdrant_client=qdrant_client, embedder=embedder,
        collection="c", dense_dim=4,
    )
    assert retriever.search("q") == []
