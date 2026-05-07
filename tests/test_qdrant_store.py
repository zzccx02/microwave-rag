# tests/test_qdrant_store.py
import pytest
from unittest.mock import MagicMock, patch
from microwave_rag.indexing.qdrant_store import QdrantStore, chunk_id_to_uuid


def test_chunk_id_to_uuid_is_stable():
    a = chunk_id_to_uuid("child.abc123.001")
    b = chunk_id_to_uuid("child.abc123.001")
    assert a == b
    assert "-" in a  # uuid format


def test_chunk_id_to_uuid_distinct_inputs_distinct_outputs():
    assert chunk_id_to_uuid("a") != chunk_id_to_uuid("b")


def test_ensure_collection_creates_when_missing():
    with patch("microwave_rag.indexing.qdrant_store.QdrantClient") as mock_cls:
        mock_client = MagicMock()
        mock_client.collection_exists.return_value = False
        mock_cls.return_value = mock_client

        store = QdrantStore(url="http://x", collection="test", dense_dim=1024)
        store.ensure_collection()

    mock_client.create_collection.assert_called_once()
    args, kwargs = mock_client.create_collection.call_args
    assert args[0] == "test"
    assert "vectors_config" in kwargs
    assert "sparse_vectors_config" in kwargs


def test_ensure_collection_skips_when_exists():
    with patch("microwave_rag.indexing.qdrant_store.QdrantClient") as mock_cls:
        mock_client = MagicMock()
        mock_client.collection_exists.return_value = True
        mock_cls.return_value = mock_client

        store = QdrantStore(url="http://x", collection="test")
        store.ensure_collection()

    mock_client.create_collection.assert_not_called()


def test_upsert_chunks_calls_embedder_and_qdrant():
    chunks = [
        {"id": "child.x.001", "content": "传输线", "context_summary": "ctx",
         "parent_id": "p", "section_path": ["第3章"]},
        {"id": "child.x.002", "content": "驻波比", "context_summary": "",
         "parent_id": "p", "section_path": ["第3章"]},
    ]
    fake_embed = {
        "dense": [[0.1] * 4, [0.2] * 4],
        "sparse": [{"1": 0.5, "2": 0.3}, {"3": 0.7}],
    }
    embedder = MagicMock()
    embedder.embed.return_value = fake_embed

    with patch("microwave_rag.indexing.qdrant_store.QdrantClient") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client

        store = QdrantStore(url="http://x", collection="test", dense_dim=4)
        n = store.upsert_chunks(chunks, embedder=embedder, batch_size=8)

    assert n == 2
    embedder.embed.assert_called_once()
    mock_client.upsert.assert_called_once()
    points = mock_client.upsert.call_args.kwargs.get("points") \
        or mock_client.upsert.call_args.args[1]
    assert len(points) == 2


@pytest.mark.integration
def test_upsert_against_live_qdrant(app_config, tmp_path):
    """Live qdrant + embedder must be running."""
    from microwave_rag.indexing import EmbedderClient
    embedder = EmbedderClient(url=app_config.embedding.url)
    assert embedder.healthz()

    store = QdrantStore(
        url=app_config.qdrant.url,
        collection="test_smoke",
        dense_dim=app_config.embedding.dim,
    )
    store.ensure_collection()
    chunks = [
        {"id": "child.smoke.000", "content": "微波是电磁波", "context_summary": "",
         "parent_id": "p", "section_path": ["test"]},
    ]
    n = store.upsert_chunks(chunks, embedder=embedder)
    assert n == 1
    # cleanup
    store.client.delete_collection("test_smoke")
