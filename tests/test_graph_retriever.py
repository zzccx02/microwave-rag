# tests/test_graph_retriever.py
from unittest.mock import MagicMock, patch
from pathlib import Path
import pytest
from microwave_rag.retrieval.graph import GraphRetriever


def test_search_returns_empty_when_storage_dir_missing(tmp_path: Path):
    missing = tmp_path / "nope"
    retriever = GraphRetriever(working_dir=str(missing), llm_client=MagicMock(), embedder=MagicMock())
    assert retriever.search("q") == []


def test_search_parses_chunk_source_ids(tmp_path: Path):
    storage = tmp_path / "lightrag_storage"
    storage.mkdir()
    # Marker file presence triggers the load attempt
    (storage / "kv_store_full_docs.json").write_text("{}", encoding="utf-8")

    fake_context_text = (
        "Entity descriptions:\n"
        "- 特性阻抗 [chunk: child.abc.000, child.abc.001] : 传输线...\n"
        "- 反射系数 [chunk: child.abc.002] : 入射波...\n"
        "Source chunks: child.abc.000, child.abc.002, child.xyz.005\n"
    )
    fake_rag = MagicMock()
    fake_rag.query.return_value = fake_context_text

    with patch("microwave_rag.retrieval.graph.LightRAG", return_value=fake_rag):
        retriever = GraphRetriever(
            working_dir=str(storage),
            llm_client=MagicMock(),
            embedder=MagicMock(),
            chunks_by_id={
                "child.abc.000": {"id": "child.abc.000", "content": "x"},
                "child.abc.001": {"id": "child.abc.001", "content": "y"},
                "child.abc.002": {"id": "child.abc.002", "content": "z"},
                "child.xyz.005": {"id": "child.xyz.005", "content": "w"},
            },
        )
        out = retriever.search("反射系数与特性阻抗的关系", top_k=10)

    ids = [r[0] for r in out]
    assert "child.abc.000" in ids
    assert "child.abc.001" in ids
    assert "child.abc.002" in ids
    assert "child.xyz.005" in ids


def test_search_dedupes_repeated_ids(tmp_path: Path):
    storage = tmp_path / "lightrag_storage"
    storage.mkdir()
    (storage / "kv_store_full_docs.json").write_text("{}", encoding="utf-8")

    fake_rag = MagicMock()
    fake_rag.query.return_value = (
        "child.a.000 ... child.a.000 ... child.a.000 ... child.b.001"
    )
    with patch("microwave_rag.retrieval.graph.LightRAG", return_value=fake_rag):
        retriever = GraphRetriever(
            working_dir=str(storage),
            llm_client=MagicMock(), embedder=MagicMock(),
            chunks_by_id={
                "child.a.000": {"id": "child.a.000"},
                "child.b.001": {"id": "child.b.001"},
            },
        )
        out = retriever.search("q")
    ids = [r[0] for r in out]
    assert ids.count("child.a.000") == 1
    assert ids.count("child.b.001") == 1


def test_unknown_chunk_ids_filtered(tmp_path: Path):
    """IDs in lightrag context that aren't in chunks_by_id are dropped."""
    storage = tmp_path / "lightrag_storage"
    storage.mkdir()
    (storage / "kv_store_full_docs.json").write_text("{}", encoding="utf-8")

    fake_rag = MagicMock()
    fake_rag.query.return_value = "child.real.000 child.ghost.999"
    with patch("microwave_rag.retrieval.graph.LightRAG", return_value=fake_rag):
        retriever = GraphRetriever(
            working_dir=str(storage),
            llm_client=MagicMock(), embedder=MagicMock(),
            chunks_by_id={"child.real.000": {"id": "child.real.000"}},
        )
        out = retriever.search("q")
    ids = [r[0] for r in out]
    assert ids == ["child.real.000"]
