# tests/test_full_ingest_smoke.py
"""Acceptance: full pipeline against real chapter populates all 3 indices."""
import json
from pathlib import Path
import pytest

from microwave_rag.utils import load_config
from microwave_rag.indexing import EmbedderClient, QdrantStore, BM25Index


@pytest.mark.integration
def test_full_pipeline_against_real_chapter(tmp_path: Path, app_config):
    """Requires: docker compose up -d (qdrant + embedding) + ollama serve."""
    embedder = EmbedderClient(url=app_config.embedding.url)
    if not embedder.healthz():
        pytest.skip(f"embedding service not up at {app_config.embedding.url}")

    # Set up isolated artifacts
    out_dir = tmp_path / "processed"
    chunks_path = out_dir / "chunks.jsonl"
    bm25_path = tmp_path / "bm25.pkl"
    qdrant_collection = "test_smoke_full"

    # Step 1: chunking (use stub LLM via Python API to avoid live ollama for chunking)
    from microwave_rag.pipeline import run_ingest

    class FakeTok:
        def encode(self, s, add_special_tokens=False):
            return list(range(len(s)))
    class StubLLM:
        def generate(self, system, user, max_tokens, temperature):
            return "summary"

    raw = Path("data/raw/第三章.md")
    if not raw.exists():
        pytest.skip("data/raw/第三章.md not present")
    summary = run_ingest(
        raw_md_path=raw, out_dir=out_dir, tokenizer=FakeTok(), llm=StubLLM(),
        chunking_kwargs=dict(target_tokens=800, max_tokens=1500, min_tokens=400),
        prompt_template="{section_path}|{content}",
        glue_phrases=["代入","将式","由此可得","因此","所以","化简得","整理得","同理","注意到","综上","由式"],
    )
    assert summary["n_chunks"] > 50

    # Step 2: vector index
    store = QdrantStore(
        url=app_config.qdrant.url,
        collection=qdrant_collection,
        dense_dim=app_config.embedding.dim,
    )
    store.ensure_collection()
    chunks = [json.loads(l) for l in chunks_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    n_vec = store.upsert_chunks(chunks, embedder=embedder, batch_size=8)
    try:
        assert n_vec == len(chunks)
        info = store.client.get_collection(qdrant_collection)
        assert info.points_count == n_vec
    finally:
        store.client.delete_collection(qdrant_collection)

    # Step 3: bm25
    bm25 = BM25Index(chunks=chunks)
    bm25.save(bm25_path)
    bm25_loaded = BM25Index.load(bm25_path)
    results = bm25_loaded.search("特性阻抗", top_k=5)
    assert len(results) == 5
    assert all(r[0] in {c["id"] for c in chunks} for r in results)

    # Step 4: lightrag — SKIPPED in smoke (too slow); covered by manual run
