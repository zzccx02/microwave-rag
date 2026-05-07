# tests/test_dense_retriever.py
from unittest.mock import MagicMock, patch
import pytest
from microwave_rag.retrieval.dense import DenseRetriever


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
    qdrant_client.search.return_value = fake_hits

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
    qdrant_client.search.assert_called_once()
    args, kwargs = qdrant_client.search.call_args
    assert kwargs["collection_name"] == "test_coll"
    assert kwargs["limit"] == 10


def test_search_uses_named_dense_vector():
    """Qdrant collections with multiple vector configs require (name, vector) tuple."""
    embedder = MagicMock()
    embedder.embed.return_value = {"dense": [[0.0] * 4], "sparse": [{}]}
    qdrant_client = MagicMock()
    qdrant_client.search.return_value = []
    retriever = DenseRetriever(
        qdrant_client=qdrant_client, embedder=embedder,
        collection="c", dense_dim=4,
    )
    retriever.search("q", top_k=5)
    args, kwargs = qdrant_client.search.call_args
    qv = kwargs["query_vector"]
    # NamedVector has .name and .vector
    assert getattr(qv, "name", None) == "dense"


def test_empty_results():
    embedder = MagicMock()
    embedder.embed.return_value = {"dense": [[0.0] * 4], "sparse": [{}]}
    qdrant_client = MagicMock()
    qdrant_client.search.return_value = []
    retriever = DenseRetriever(
        qdrant_client=qdrant_client, embedder=embedder,
        collection="c", dense_dim=4,
    )
    assert retriever.search("q") == []
