# Stage 4 — Hybrid Retrieval + Generation + Citation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Take the three populated indices from Stage 3 (Qdrant dense+sparse, BM25, LightRAG graph) and turn them into an end-to-end Q&A pipeline: user query → three-way retrieval → RRF fusion → reranker → context construction with parent fill + formula reference fill → DeepSeek-R1-14B generation → answer with section-level citations and trace. Expose via FastAPI `/query` endpoint and a minimal Streamlit demo for the user to ask questions.

**Architecture:** Three retriever classes wrap the three indices; RRF fuses their results; reranker re-orders top candidates; ContextBuilder pulls parent chunks and missing referenced formulas into a token-bounded context; AnswerGenerator builds a strict prompt asking for verbatim LaTeX and section citations, calls Ollama, returns structured (answer, citations, trace). FastAPI exposes `/query`; Streamlit hits FastAPI for a clickable demo.

**Tech Stack:** Existing — qdrant-client, lightrag-hku, FlagEmbedding via HTTP, Ollama via httpx. New — FastAPI route handlers, Streamlit, KaTeX (via streamlit-mathjax or markdown rendering).

**Aligned spec:** `docs/specs/2026-05-05-microwave-rag-design.md` v1.2 §8 (Retrieval and Generation).

**Prerequisites at execution time:**
- All Stage 0-3 commits merged into `feat/stage0-2` branch (verified — 112 unit tests + 5 integration tests passing as of commit `17db643`)
- Qdrant docker container running at `localhost:6333` with a populated collection `microwave_rag` (or override via `--collection`)
- bge-m3 embedding service running on host at `localhost:8001` (GPU)
- bge-reranker-v2-m3 service running on host at `localhost:8002` (GPU)
- Ollama running with `deepseek-r1:14b` pulled
- BM25 pickle index at `data/processed/bm25_index.pkl`
- (Optional) LightRAG storage at `data/processed/lightrag_storage` — if absent, GraphRetriever returns empty results and pipeline still works on dense+sparse alone

If LightRAG hasn't been built yet (it requires hours of LLM extraction), tasks T7-T12 still work — they just retrieve from 2 of 3 indices. Build it offline overnight via `python scripts/05_build_lightrag.py --chunks data/processed/<dir>/chunks.jsonl`.

---

## File Structure

```
microwave-rag/
├── pyproject.toml                                     # MODIFY: add streamlit
├── configs/
│   ├── default.yaml                                   # MODIFY: add retrieval block
│   └── prompts/
│       └── qa_system.txt                              # NEW (T9): generation system prompt
├── src/microwave_rag/
│   ├── retrieval/                                     # NEW package
│   │   ├── __init__.py
│   │   ├── reranker_client.py                         # NEW (T1)
│   │   ├── dense.py                                   # NEW (T2)
│   │   ├── sparse.py                                  # NEW (T3)
│   │   ├── graph.py                                   # NEW (T4)
│   │   ├── rrf.py                                     # NEW (T5)
│   │   └── hybrid.py                                  # NEW (T6)
│   ├── generation/
│   │   ├── context_builder.py                         # NEW (T7)
│   │   ├── citation.py                                # NEW (T8)
│   │   ├── answer_generator.py                        # NEW (T9)
│   │   └── (existing: ollama_client.py, __init__.py)
│   └── pipeline/
│       └── query.py                                   # NEW (T10): top-level QueryPipeline
├── app/                                               # NEW directory
│   ├── api.py                                         # NEW (T11): FastAPI /query
│   └── ui_streamlit.py                                # NEW (T12): minimal demo
├── scripts/
│   ├── chat_cli.py                                    # NEW (T10): CLI Q&A loop
│   ├── start_api.ps1                                  # NEW (T11)
│   └── start_ui.ps1                                   # NEW (T12)
└── tests/
    ├── test_reranker_client.py                        # NEW (T1)
    ├── test_dense_retriever.py                        # NEW (T2)
    ├── test_sparse_retriever.py                       # NEW (T3)
    ├── test_graph_retriever.py                        # NEW (T4)
    ├── test_rrf.py                                    # NEW (T5)
    ├── test_hybrid_retriever.py                       # NEW (T6)
    ├── test_context_builder.py                        # NEW (T7)
    ├── test_citation.py                               # NEW (T8)
    ├── test_answer_generator.py                       # NEW (T9)
    ├── test_query_pipeline.py                         # NEW (T10)
    └── test_api.py                                    # NEW (T11)
```

---

## Task 1: RerankerClient (HTTP wrapper for bge-reranker-v2-m3)

**Files:**
- Create: `src/microwave_rag/retrieval/__init__.py`
- Create: `src/microwave_rag/retrieval/reranker_client.py`
- Create: `tests/test_reranker_client.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_reranker_client.py
from unittest.mock import patch, MagicMock
import pytest
from microwave_rag.retrieval.reranker_client import RerankerClient


def test_rerank_returns_ordered_results():
    fake_response = {
        "results": [
            {"index": 2, "score": 0.91},
            {"index": 0, "score": 0.55},
            {"index": 1, "score": 0.10},
        ]
    }
    with patch("httpx.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client_cls.return_value.__enter__.return_value = mock_client
        mock_response = MagicMock()
        mock_response.json.return_value = fake_response
        mock_response.raise_for_status = MagicMock()
        mock_client.post.return_value = mock_response

        client = RerankerClient(url="http://fake:8002")
        out = client.rerank("query", ["a", "b", "c"], top_n=2)

    assert out == [(2, 0.91), (0, 0.55)]
    mock_client.post.assert_called_once()
    args, kwargs = mock_client.post.call_args
    assert args[0].endswith("/rerank")
    assert kwargs["json"]["query"] == "query"
    assert kwargs["json"]["candidates"] == ["a", "b", "c"]
    assert kwargs["json"]["top_n"] == 2


def test_rerank_no_top_n_returns_all():
    fake_response = {"results": [{"index": 0, "score": 0.5}]}
    with patch("httpx.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client_cls.return_value.__enter__.return_value = mock_client
        mock_response = MagicMock()
        mock_response.json.return_value = fake_response
        mock_response.raise_for_status = MagicMock()
        mock_client.post.return_value = mock_response

        client = RerankerClient(url="http://fake:8002")
        out = client.rerank("q", ["a"])

    assert out == [(0, 0.5)]
    args, kwargs = mock_client.post.call_args
    assert "top_n" not in kwargs["json"] or kwargs["json"]["top_n"] is None


def test_url_trailing_slash_stripped():
    c = RerankerClient(url="http://x:8002/")
    assert c.url == "http://x:8002"


def test_healthz_returns_true_when_200():
    with patch("httpx.get") as mock_get:
        mock_get.return_value.status_code = 200
        c = RerankerClient(url="http://x:8002")
        assert c.healthz() is True


def test_healthz_returns_false_on_exception():
    with patch("httpx.get", side_effect=Exception("boom")):
        c = RerankerClient(url="http://x:8002")
        assert c.healthz() is False


@pytest.mark.integration
def test_rerank_against_live_service(app_config):
    c = RerankerClient(url=app_config.reranker.url)
    if not c.healthz():
        pytest.skip("reranker service not up")
    out = c.rerank(
        "传输线特性阻抗的定义",
        [
            "特性阻抗 Z0 = sqrt(L/C) 是传输线的固有参数",
            "驻波比描述电压的不均匀程度",
            "史密斯圆图是匹配设计工具",
        ],
        top_n=2,
    )
    assert len(out) == 2
    assert out[0][0] == 0  # first candidate (about 特性阻抗) should win
    assert out[0][1] > out[1][1]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_reranker_client.py -v`
Expected: ImportError on RerankerClient.

- [ ] **Step 3: Write `src/microwave_rag/retrieval/__init__.py`**

```python
from microwave_rag.retrieval.reranker_client import RerankerClient

__all__ = ["RerankerClient"]
```

- [ ] **Step 4: Write `src/microwave_rag/retrieval/reranker_client.py`**

```python
from __future__ import annotations
from typing import Any
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential


class RerankerClient:
    def __init__(self, url: str, timeout: float = 60.0) -> None:
        self.url = url.rstrip("/")
        self.timeout = timeout

    def healthz(self) -> bool:
        try:
            r = httpx.get(f"{self.url}/healthz", timeout=5.0)
            return r.status_code == 200
        except Exception:
            return False

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    def rerank(
        self,
        query: str,
        candidates: list[str],
        top_n: int | None = None,
    ) -> list[tuple[int, float]]:
        payload: dict[str, Any] = {"query": query, "candidates": candidates}
        if top_n is not None:
            payload["top_n"] = top_n
        with httpx.Client(timeout=self.timeout) as c:
            r = c.post(f"{self.url}/rerank", json=payload)
            r.raise_for_status()
            data = r.json()
        return [(item["index"], item["score"]) for item in data["results"]]
```

- [ ] **Step 5: Run unit tests**

Run: `pytest tests/test_reranker_client.py -m "not integration" -v`
Expected: 5 PASS.

- [ ] **Step 6: Run integration test (reranker service must be running)**

Run: `pytest tests/test_reranker_client.py -m integration -v`
Expected: 1 PASS in <2s.

- [ ] **Step 7: Run full regression suite**

Run: `pytest -m "not integration" -v`
Expected: 112 + 5 = 117 PASS.

- [ ] **Step 8: Commit**

```bash
git add src/microwave_rag/retrieval/ tests/test_reranker_client.py
git commit -m "feat(retrieval): RerankerClient HTTP wrapper for bge-reranker-v2-m3"
```

---

## Task 2: DenseRetriever

Wraps Qdrant dense vector search via the EmbedderClient (T2 of Plan A) and QdrantClient.

**Files:**
- Create: `src/microwave_rag/retrieval/dense.py`
- Create: `tests/test_dense_retriever.py`
- Modify: `src/microwave_rag/retrieval/__init__.py`

- [ ] **Step 1: Write the failing test**

```python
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
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_dense_retriever.py -v`
Expected: ImportError.

- [ ] **Step 3: Write `src/microwave_rag/retrieval/dense.py`**

```python
from __future__ import annotations
from qdrant_client import QdrantClient
from qdrant_client.models import NamedVector

from microwave_rag.indexing.embedder_client import EmbedderClient


class DenseRetriever:
    def __init__(
        self,
        *,
        qdrant_client: QdrantClient,
        embedder: EmbedderClient,
        collection: str,
        dense_dim: int = 1024,
    ) -> None:
        self.client = qdrant_client
        self.embedder = embedder
        self.collection = collection
        self.dense_dim = dense_dim

    def search(self, query: str, top_k: int = 30) -> list[tuple[str, float, dict]]:
        out = self.embedder.embed([query], return_dense=True, return_sparse=False)
        dense_vec = out["dense"][0]
        hits = self.client.search(
            collection_name=self.collection,
            query_vector=NamedVector(name="dense", vector=dense_vec),
            limit=top_k,
            with_payload=True,
        )
        return [(h.payload["id"], float(h.score), h.payload) for h in hits]
```

- [ ] **Step 4: Update `src/microwave_rag/retrieval/__init__.py`**

```python
from microwave_rag.retrieval.reranker_client import RerankerClient
from microwave_rag.retrieval.dense import DenseRetriever

__all__ = ["RerankerClient", "DenseRetriever"]
```

- [ ] **Step 5: Run tests**

Run: `pytest tests/test_dense_retriever.py -v`
Expected: 3 PASS.

- [ ] **Step 6: Commit**

```bash
git add src/microwave_rag/retrieval/ tests/test_dense_retriever.py
git commit -m "feat(retrieval): DenseRetriever via Qdrant named-vector search"
```

---

## Task 3: SparseRetriever

Two parallel paths fused: Qdrant sparse vector + BM25 (jieba). Both consume the same `chunks` so `chunk_id` namespace is identical.

**Files:**
- Create: `src/microwave_rag/retrieval/sparse.py`
- Create: `tests/test_sparse_retriever.py`
- Modify: `src/microwave_rag/retrieval/__init__.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_sparse_retriever.py
from unittest.mock import MagicMock
from microwave_rag.retrieval.sparse import SparseRetriever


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
    qclient.search.return_value = fake_hits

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
    qclient.search.return_value = fake_hits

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
    """Qdrant sparse vector queries need NamedSparseVector or equivalent shape."""
    embedder = MagicMock()
    embedder.embed.return_value = {"dense": [[0.0]], "sparse": [{"1": 0.5}]}
    qclient = MagicMock()
    qclient.search.return_value = []
    bm25 = MagicMock()
    bm25.search.return_value = []
    retriever = SparseRetriever(
        qdrant_client=qclient, embedder=embedder, collection="c",
        bm25_index=bm25,
    )
    retriever.search("q", top_k=5)
    args, kwargs = qclient.search.call_args
    qv = kwargs["query_vector"]
    assert getattr(qv, "name", None) == "sparse"


def test_bm25_only_when_qdrant_returns_nothing():
    embedder = MagicMock()
    embedder.embed.return_value = {"dense": [[0.0]], "sparse": [{}]}
    qclient = MagicMock()
    qclient.search.return_value = []
    bm25 = MagicMock()
    bm25.search.return_value = [("c.005", 1.5)]

    retriever = SparseRetriever(
        qdrant_client=qclient, embedder=embedder, collection="c",
        bm25_index=bm25, chunks_by_id={"c.005": {"id": "c.005", "content": "ok"}},
    )
    out = retriever.search("q")
    assert out == [("c.005", 1.5, {"id": "c.005", "content": "ok"})]
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_sparse_retriever.py -v`
Expected: ImportError.

- [ ] **Step 3: Write `src/microwave_rag/retrieval/sparse.py`**

```python
from __future__ import annotations
from typing import Any
from qdrant_client import QdrantClient
from qdrant_client.models import NamedSparseVector, SparseVector

from microwave_rag.indexing.embedder_client import EmbedderClient
from microwave_rag.indexing.bm25_index import BM25Index


class SparseRetriever:
    """Hybrid sparse retriever: Qdrant sparse vector OR BM25, merged by max score
    per chunk_id.

    `chunks_by_id` maps chunk_id -> chunk dict; required to enrich BM25 hits with
    payload data (BM25 only knows ids and scores).
    """

    def __init__(
        self,
        *,
        qdrant_client: QdrantClient,
        embedder: EmbedderClient,
        collection: str,
        bm25_index: BM25Index | None = None,
        chunks_by_id: dict[str, dict] | None = None,
    ) -> None:
        self.client = qdrant_client
        self.embedder = embedder
        self.collection = collection
        self.bm25 = bm25_index
        self.chunks_by_id = chunks_by_id or {}

    def search(self, query: str, top_k: int = 30) -> list[tuple[str, float, dict]]:
        merged: dict[str, tuple[float, dict]] = {}

        # Path A: Qdrant sparse
        out = self.embedder.embed([query], return_dense=False, return_sparse=True)
        sparse_dict = out["sparse"][0]
        if sparse_dict:
            sv = SparseVector(
                indices=[int(k) for k in sparse_dict.keys()],
                values=[float(v) for v in sparse_dict.values()],
            )
            hits = self.client.search(
                collection_name=self.collection,
                query_vector=NamedSparseVector(name="sparse", vector=sv),
                limit=top_k,
                with_payload=True,
            )
            for h in hits:
                cid = h.payload["id"]
                score = float(h.score)
                if cid not in merged or score > merged[cid][0]:
                    merged[cid] = (score, h.payload)

        # Path B: BM25
        if self.bm25 is not None:
            for cid, score in self.bm25.search(query, top_k=top_k):
                payload = self.chunks_by_id.get(cid) or {"id": cid}
                if cid not in merged or score > merged[cid][0]:
                    merged[cid] = (float(score), payload)

        items = [(cid, s, p) for cid, (s, p) in merged.items()]
        items.sort(key=lambda x: x[1], reverse=True)
        return items[:top_k]
```

- [ ] **Step 4: Update `src/microwave_rag/retrieval/__init__.py`**

```python
from microwave_rag.retrieval.reranker_client import RerankerClient
from microwave_rag.retrieval.dense import DenseRetriever
from microwave_rag.retrieval.sparse import SparseRetriever

__all__ = ["RerankerClient", "DenseRetriever", "SparseRetriever"]
```

- [ ] **Step 5: Run tests**

Run: `pytest tests/test_sparse_retriever.py -v`
Expected: 4 PASS.

- [ ] **Step 6: Commit**

```bash
git add src/microwave_rag/retrieval/ tests/test_sparse_retriever.py
git commit -m "feat(retrieval): SparseRetriever fusing Qdrant sparse + BM25"
```

---

## Task 4: GraphRetriever (LightRAG)

Wraps LightRAG's `query()` API with mode `"local"` (entity-centric, fast) and `"global"` (relation-centric, broader). Returns chunk_ids matched against the chunk store.

LightRAG 1.4.16's `query` signature:
```python
LightRAG.query(query: str, param: QueryParam = ...) -> str | dict
```
With `param=QueryParam(mode="local"|"global"|"hybrid"|"naive", only_need_context=True)` it returns the raw retrieved context (chunks + entity descriptions). We use `mode="hybrid"` (LightRAG's dual-level) and parse out chunk-source IDs.

**Files:**
- Create: `src/microwave_rag/retrieval/graph.py`
- Create: `tests/test_graph_retriever.py`
- Modify: `src/microwave_rag/retrieval/__init__.py`

- [ ] **Step 1: Write the failing test**

```python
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
        "- 特性阻抗 [chunk: child.abc.000, child.def.001] : 传输线...\n"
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
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_graph_retriever.py -v`
Expected: ImportError.

- [ ] **Step 3: Write `src/microwave_rag/retrieval/graph.py`**

```python
from __future__ import annotations
import re
from pathlib import Path

from lightrag import LightRAG, QueryParam
from lightrag.utils import EmbeddingFunc

from microwave_rag.generation.ollama_client import OllamaClient
from microwave_rag.indexing.embedder_client import EmbedderClient
from microwave_rag.utils.logger import get_logger

log = get_logger("graph_retriever")


# Match chunk ids that look like `child.<10hex>[.intro].<3-digit>` or
# `parent.<10hex>[.intro]` so we can pull them out of LightRAG's free-form
# context text.
_CHUNK_ID_RE = re.compile(r"\b((?:child|parent)\.[0-9a-f]{10}(?:\.intro)?(?:\.\d{3})?)\b")


class GraphRetriever:
    """Wraps LightRAG hybrid (dual-level) query.

    Returns chunk-level results: LightRAG produces a context string mixing
    entity descriptions, relation summaries, and chunk excerpts; we extract
    chunk_ids that appear in that string and filter them through `chunks_by_id`.

    Score is a positional rank-based score (1.0, 0.99, ...) — LightRAG doesn't
    return per-chunk relevance scores in `only_need_context=True` mode, so we
    impute ranks. RRF fusion later normalizes anyway.
    """

    def __init__(
        self,
        *,
        working_dir: str,
        llm_client: OllamaClient,
        embedder: EmbedderClient,
        chunks_by_id: dict[str, dict] | None = None,
        embedding_dim: int = 1024,
        max_token_size: int = 8192,
    ) -> None:
        self.working_dir = Path(working_dir)
        self.chunks_by_id = chunks_by_id or {}
        self.rag: LightRAG | None = None

        if not self.working_dir.exists():
            log.warning(
                "lightrag working_dir {} does not exist; GraphRetriever will return []",
                self.working_dir,
            )
            return

        # Replicate the wiring from LightRAGBuilder so the loaded graph can be queried.
        async def _llm_func(prompt, system_prompt=None, history_messages=None, **kw):
            return llm_client.generate(
                system=system_prompt or "You are a helpful assistant.",
                user=prompt,
                max_tokens=kw.get("max_tokens", 2048),
                temperature=kw.get("temperature", 0.0),
            )

        async def _embedding_func(texts):
            out = embedder.embed(texts, return_dense=True, return_sparse=False)
            return out["dense"]

        self.rag = LightRAG(
            working_dir=str(self.working_dir),
            llm_model_func=_llm_func,
            embedding_func=EmbeddingFunc(
                embedding_dim=embedding_dim,
                max_token_size=max_token_size,
                func=_embedding_func,
            ),
        )

    def search(self, query: str, top_k: int = 20) -> list[tuple[str, float, dict]]:
        if self.rag is None:
            return []
        try:
            ctx_text = self.rag.query(
                query,
                param=QueryParam(mode="hybrid", only_need_context=True, top_k=top_k),
            )
        except Exception as e:
            log.error("LightRAG query failed: {}", e)
            return []
        if not isinstance(ctx_text, str):
            ctx_text = str(ctx_text)

        seen: list[str] = []
        for m in _CHUNK_ID_RE.finditer(ctx_text):
            cid = m.group(1)
            if cid in self.chunks_by_id and cid not in seen:
                seen.append(cid)
            if len(seen) >= top_k:
                break

        n = len(seen)
        return [
            (cid, 1.0 - (i / max(n, 1)) * 0.5, self.chunks_by_id[cid])
            for i, cid in enumerate(seen)
        ]
```

- [ ] **Step 4: Update `src/microwave_rag/retrieval/__init__.py`**

```python
from microwave_rag.retrieval.reranker_client import RerankerClient
from microwave_rag.retrieval.dense import DenseRetriever
from microwave_rag.retrieval.sparse import SparseRetriever
from microwave_rag.retrieval.graph import GraphRetriever

__all__ = ["RerankerClient", "DenseRetriever", "SparseRetriever", "GraphRetriever"]
```

- [ ] **Step 5: Run tests**

Run: `pytest tests/test_graph_retriever.py -v`
Expected: 4 PASS.

- [ ] **Step 6: Commit**

```bash
git add src/microwave_rag/retrieval/ tests/test_graph_retriever.py
git commit -m "feat(retrieval): GraphRetriever wrapping LightRAG hybrid mode with chunk-id extraction"
```

---

## Task 5: RRF fusion

**Files:**
- Create: `src/microwave_rag/retrieval/rrf.py`
- Create: `tests/test_rrf.py`
- Modify: `src/microwave_rag/retrieval/__init__.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_rrf.py
from microwave_rag.retrieval.rrf import rrf_fuse


def test_single_list_passthrough_keeps_order():
    res = rrf_fuse([("a", 0.9, {}), ("b", 0.5, {})], k=60)
    assert [r[0] for r in res] == ["a", "b"]


def test_two_lists_fuse_by_inverse_rank():
    a = [("x", 1.0, {"id": "x"}), ("y", 0.9, {"id": "y"}), ("z", 0.8, {"id": "z"})]
    b = [("z", 0.95, {"id": "z"}), ("y", 0.85, {"id": "y"}), ("w", 0.5, {"id": "w"})]
    out = rrf_fuse(a, b, k=60)
    ids = [r[0] for r in out]
    # y appears in both rank 2 -> highest fused score; z appears at ranks 3+1; x and w only once
    assert ids[0] in {"y", "z"}
    assert "x" in ids
    assert "w" in ids
    # Per-list weights default to 1.0; fused score is sum of 1/(60+rank)
    # y = 1/62 + 1/62 ≈ 0.0323
    # z = 1/63 + 1/61 ≈ 0.0322
    # so y > z
    assert ids[0] == "y"


def test_weights_apply():
    a = [("x", 0.0, {"id": "x"}), ("y", 0.0, {"id": "y"})]
    b = [("y", 0.0, {"id": "y"}), ("x", 0.0, {"id": "x"})]
    # default weights → x and y tied at the same fused score, order is by id insertion
    # weight a=2.0 gives x extra weight at rank 0
    res = rrf_fuse(a, b, k=60, weights=(2.0, 1.0))
    # x's score = 2 * 1/61 + 1 * 1/62, y's = 2 * 1/62 + 1 * 1/61
    # x > y because rank-0 is weighted more
    assert res[0][0] == "x"


def test_payloads_preserved():
    a = [("x", 0.5, {"id": "x", "content": "from a"})]
    b = [("x", 0.5, {"id": "x", "content": "from b", "extra": 1})]
    res = rrf_fuse(a, b)
    assert res[0][0] == "x"
    payload = res[0][2]
    assert payload.get("content") == "from a" or payload.get("content") == "from b"
    # First-seen payload wins (a comes first in args)
    assert payload["content"] == "from a"


def test_empty_lists_handled():
    res = rrf_fuse([], [], [("x", 0.1, {"id": "x"})])
    assert [r[0] for r in res] == ["x"]


def test_returns_top_k_when_specified():
    a = [(f"id{i}", 1.0, {"id": f"id{i}"}) for i in range(10)]
    res = rrf_fuse(a, top_k=3)
    assert len(res) == 3
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_rrf.py -v`
Expected: ImportError.

- [ ] **Step 3: Write `src/microwave_rag/retrieval/rrf.py`**

```python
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
```

- [ ] **Step 4: Update `src/microwave_rag/retrieval/__init__.py`**

```python
from microwave_rag.retrieval.reranker_client import RerankerClient
from microwave_rag.retrieval.dense import DenseRetriever
from microwave_rag.retrieval.sparse import SparseRetriever
from microwave_rag.retrieval.graph import GraphRetriever
from microwave_rag.retrieval.rrf import rrf_fuse

__all__ = [
    "RerankerClient", "DenseRetriever", "SparseRetriever",
    "GraphRetriever", "rrf_fuse",
]
```

- [ ] **Step 5: Run tests**

Run: `pytest tests/test_rrf.py -v`
Expected: 6 PASS.

- [ ] **Step 6: Commit**

```bash
git add src/microwave_rag/retrieval/ tests/test_rrf.py
git commit -m "feat(retrieval): RRF fusion utility"
```

---

## Task 6: HybridRetriever

The orchestrator that runs the three retrievers, RRF-fuses, and reranks. Per spec §8.1: dense top-30, sparse top-30, graph top-20, RRF, then reranker top-6 to top-8.

**Files:**
- Create: `src/microwave_rag/retrieval/hybrid.py`
- Create: `tests/test_hybrid_retriever.py`
- Modify: `src/microwave_rag/retrieval/__init__.py`
- Modify: `configs/default.yaml`
- Modify: `src/microwave_rag/utils/config.py`

- [ ] **Step 1: Add retrieval block to `configs/default.yaml`**

After the existing `indexing:` block, append:

```yaml
retrieval:
  dense_top_k: 30
  sparse_top_k: 30
  graph_top_k: 20
  rrf_k: 60
  rrf_weights:
    dense: 1.0
    sparse: 0.8
    graph: 0.6
  rerank_top_n: 8
  rerank_pool: 50
```

- [ ] **Step 2: Add `RetrievalConfig` to `src/microwave_rag/utils/config.py`**

After existing `class IndexingConfig(BaseModel): ...`, add:

```python
class RetrievalConfig(BaseModel):
    dense_top_k: int = 30
    sparse_top_k: int = 30
    graph_top_k: int = 20
    rrf_k: int = 60
    rrf_weights: dict[str, float] = Field(
        default_factory=lambda: {"dense": 1.0, "sparse": 0.8, "graph": 0.6}
    )
    rerank_top_n: int = 8
    rerank_pool: int = 50
```

In `class AppConfig(BaseSettings):`, add a field:

```python
    retrieval: RetrievalConfig = RetrievalConfig()
```

- [ ] **Step 3: Write the failing test**

```python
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
```

- [ ] **Step 4: Run to verify failure**

Run: `pytest tests/test_hybrid_retriever.py -v`
Expected: ImportError.

- [ ] **Step 5: Write `src/microwave_rag/retrieval/hybrid.py`**

```python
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
```

- [ ] **Step 6: Update `src/microwave_rag/retrieval/__init__.py`**

```python
from microwave_rag.retrieval.reranker_client import RerankerClient
from microwave_rag.retrieval.dense import DenseRetriever
from microwave_rag.retrieval.sparse import SparseRetriever
from microwave_rag.retrieval.graph import GraphRetriever
from microwave_rag.retrieval.rrf import rrf_fuse
from microwave_rag.retrieval.hybrid import HybridRetriever

__all__ = [
    "RerankerClient", "DenseRetriever", "SparseRetriever",
    "GraphRetriever", "rrf_fuse", "HybridRetriever",
]
```

- [ ] **Step 7: Run tests**

Run: `pytest tests/test_hybrid_retriever.py -v`
Expected: 4 PASS.

- [ ] **Step 8: Commit**

```bash
git add src/microwave_rag/retrieval/ tests/test_hybrid_retriever.py configs/default.yaml src/microwave_rag/utils/config.py
git commit -m "feat(retrieval): HybridRetriever with RRF + optional reranker"
```

---

## Task 7: ContextBuilder

Per spec §8.3: take top reranked chunks, fill in their parent chunks where token budget allows, scan referenced formula IDs and inject any missing formulas via the reverse index, sort by section order, hard-cap at 8K tokens.

**Files:**
- Create: `src/microwave_rag/generation/context_builder.py`
- Create: `tests/test_context_builder.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_context_builder.py
from microwave_rag.generation.context_builder import ContextBuilder


class FakeTok:
    def encode(self, s, add_special_tokens=False):
        return list(range(len(s)))


def _child(cid, parent_id, content, refs=None, contained=None, path=None):
    return {
        "id": cid,
        "parent_id": parent_id,
        "content": content,
        "context_summary": "",
        "formulas_contained": contained or [],
        "formulas_referenced": refs or [],
        "section_path": path or ["第3章", "3.1"],
        "token_count": len(content),
    }


def _parent(pid, content, path=None):
    return {
        "id": pid,
        "content": content,
        "section_path": path or ["第3章", "3.1"],
        "token_count": len(content),
    }


def test_simple_passthrough_when_budget_tight():
    chunks = [_child("c1", "p1", "短内容")]
    parents_by_id = {"p1": _parent("p1", "全节内容包括 c1 和别的")}
    formula_index = {}

    builder = ContextBuilder(
        parents_by_id=parents_by_id, chunks_by_id={"c1": chunks[0]},
        formula_index=formula_index, tokenizer=FakeTok(),
        max_tokens=10,  # below parent size
    )
    out = builder.build([(c["id"], 0.9, c) for c in chunks])
    # parent doesn't fit, only child returned
    assert "短内容" in out["text"]
    assert "全节内容" not in out["text"]


def test_parent_fill_when_budget_allows():
    chunks = [_child("c1", "p1", "短")]
    parents_by_id = {"p1": _parent("p1", "前文 短 后文。")}
    builder = ContextBuilder(
        parents_by_id=parents_by_id, chunks_by_id={"c1": chunks[0]},
        formula_index={}, tokenizer=FakeTok(),
        max_tokens=200,
    )
    out = builder.build([(c["id"], 0.9, c) for c in chunks])
    assert "前文" in out["text"]


def test_formula_reference_pulled_via_reverse_index():
    chunks = [_child("c1", "p1", "代入式(3-15)即可", refs=["3-15"])]
    parents_by_id = {"p1": _parent("p1", "代入式(3-15)即可")}
    referenced_chunk = _child("c2", "p2", "$$Z_0=\\sqrt{L/C}\\tag{3-15}$$", contained=["3-15"])
    formula_index = {"3-15": {"chunk_id": "c2", "parent_id": "p2", "duplicates": []}}
    builder = ContextBuilder(
        parents_by_id={**parents_by_id, "p2": _parent("p2", referenced_chunk["content"])},
        chunks_by_id={"c1": chunks[0], "c2": referenced_chunk},
        formula_index=formula_index, tokenizer=FakeTok(),
        max_tokens=500,
    )
    out = builder.build([(c["id"], 0.9, c) for c in chunks])
    assert "Z_0=\\sqrt" in out["text"]
    assert "[公式 (3-15)]" in out["text"] or "(3-15)" in out["text"]


def test_orders_by_section_path():
    a = _child("c1", "p1", "ch3 sec2", path=["第3章", "3.2 节"])
    b = _child("c2", "p2", "ch3 sec1", path=["第3章", "3.1 节"])
    parents = {
        "p1": _parent("p1", "ch3 sec2", path=a["section_path"]),
        "p2": _parent("p2", "ch3 sec1", path=b["section_path"]),
    }
    builder = ContextBuilder(
        parents_by_id=parents,
        chunks_by_id={"c1": a, "c2": b},
        formula_index={}, tokenizer=FakeTok(),
        max_tokens=500,
    )
    # input order is 3.2 then 3.1; output should reorder to 3.1 then 3.2
    out = builder.build([(a["id"], 0.9, a), (b["id"], 0.85, b)])
    pos1 = out["text"].find("ch3 sec1")
    pos2 = out["text"].find("ch3 sec2")
    assert 0 <= pos1 < pos2


def test_missing_formula_chunk_skipped_gracefully():
    chunks = [_child("c1", "p1", "代入式(3-99)", refs=["3-99"])]
    parents_by_id = {"p1": _parent("p1", "代入式(3-99)")}
    formula_index = {"3-99": {"chunk_id": "c-ghost", "parent_id": "p-ghost", "duplicates": []}}
    builder = ContextBuilder(
        parents_by_id=parents_by_id, chunks_by_id={"c1": chunks[0]},
        formula_index=formula_index, tokenizer=FakeTok(),
        max_tokens=500,
    )
    out = builder.build([(c["id"], 0.9, c) for c in chunks])
    # didn't crash; original content still present
    assert "代入式(3-99)" in out["text"]


def test_provenance_records_each_unit():
    chunks = [_child("c1", "p1", "x")]
    builder = ContextBuilder(
        parents_by_id={"p1": _parent("p1", "x")},
        chunks_by_id={"c1": chunks[0]},
        formula_index={}, tokenizer=FakeTok(),
        max_tokens=100,
    )
    out = builder.build([(c["id"], 0.9, c) for c in chunks])
    assert isinstance(out["provenance"], list)
    assert any(p["chunk_id"] == "c1" for p in out["provenance"])
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_context_builder.py -v`
Expected: ImportError.

- [ ] **Step 3: Write `src/microwave_rag/generation/context_builder.py`**

```python
from __future__ import annotations
from typing import Any, Iterable

from microwave_rag.utils.tokenizer import TokenizerLike, count_tokens


def _section_sort_key(path: list[str]) -> tuple:
    """Tuple of path components for stable lexicographic-by-path ordering."""
    return tuple(path)


class ContextBuilder:
    """Assembles the model-facing context block from retrieved chunks.

    Strategy:
      1. For each retrieved child chunk, try to upgrade to its parent chunk
         (parent has more context, less fragmentation). Only upgrade if the
         parent fits within the token budget.
      2. Scan formulas_referenced across selected units; pull in any missing
         ones via formula_index reverse lookup (cap: 2 extra).
      3. Sort units by section_path.
      4. Concatenate with section headers and chunk-id markers for citation.
    """

    def __init__(
        self,
        *,
        parents_by_id: dict[str, dict],
        chunks_by_id: dict[str, dict],
        formula_index: dict[str, dict],
        tokenizer: TokenizerLike,
        max_tokens: int = 8000,
        max_extra_formulas: int = 2,
    ) -> None:
        self.parents_by_id = parents_by_id
        self.chunks_by_id = chunks_by_id
        self.formula_index = formula_index
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.max_extra_formulas = max_extra_formulas

    def build(
        self, retrieved: list[tuple[str, float, dict]]
    ) -> dict[str, Any]:
        used_ids: set[str] = set()
        units: list[dict] = []  # each: {kind: 'parent'|'child', id, content, section_path, source_chunk_id}
        budget = self.max_tokens

        # Pass 1: upgrade child -> parent where it fits
        for cid, _score, child in retrieved:
            parent_id = child.get("parent_id")
            parent = self.parents_by_id.get(parent_id) if parent_id else None
            if parent and parent_id not in used_ids:
                p_tokens = count_tokens(parent["content"], self.tokenizer)
                if p_tokens <= budget:
                    units.append({
                        "kind": "parent",
                        "id": parent_id,
                        "content": parent["content"],
                        "section_path": parent.get("section_path", child.get("section_path", [])),
                        "source_chunk_id": cid,
                        "tokens": p_tokens,
                    })
                    used_ids.add(parent_id)
                    budget -= p_tokens
                    continue
            # Fall back to the child itself
            if cid not in used_ids:
                c_tokens = count_tokens(child["content"], self.tokenizer)
                if c_tokens <= budget:
                    units.append({
                        "kind": "child",
                        "id": cid,
                        "content": child["content"],
                        "section_path": child.get("section_path", []),
                        "source_chunk_id": cid,
                        "tokens": c_tokens,
                    })
                    used_ids.add(cid)
                    budget -= c_tokens

        # Pass 2: pull in missing referenced formulas (≤ max_extra_formulas)
        referenced: list[str] = []
        for u in units:
            child_meta = self.chunks_by_id.get(u["source_chunk_id"], {})
            for fid in child_meta.get("formulas_referenced", []):
                if fid not in referenced:
                    referenced.append(fid)

        contained: set[str] = set()
        for u in units:
            child_meta = self.chunks_by_id.get(u["source_chunk_id"], {})
            for fid in child_meta.get("formulas_contained", []):
                contained.add(fid)

        extras_added = 0
        for fid in referenced:
            if extras_added >= self.max_extra_formulas:
                break
            if fid in contained:
                continue
            entry = self.formula_index.get(fid)
            if not entry:
                continue
            target_chunk = self.chunks_by_id.get(entry["chunk_id"])
            if not target_chunk:
                continue
            t_tokens = count_tokens(target_chunk["content"], self.tokenizer)
            if t_tokens > budget:
                continue
            units.append({
                "kind": "formula_extra",
                "id": entry["chunk_id"],
                "content": target_chunk["content"],
                "section_path": target_chunk.get("section_path", []),
                "source_chunk_id": entry["chunk_id"],
                "tokens": t_tokens,
            })
            budget -= t_tokens
            extras_added += 1
            contained.add(fid)

        # Pass 3: stable sort by section path
        units.sort(key=lambda u: _section_sort_key(u["section_path"]))

        # Pass 4: render
        parts: list[str] = []
        provenance: list[dict] = []
        for u in units:
            header = " > ".join(u["section_path"])
            tag = ""
            if u["kind"] == "formula_extra":
                tag = "[补充公式] "
            parts.append(f"### {tag}{header}\n[chunk: {u['id']}]\n{u['content']}")
            provenance.append({
                "kind": u["kind"],
                "chunk_id": u["id"],
                "section_path": u["section_path"],
                "source_chunk_id": u["source_chunk_id"],
                "tokens": u["tokens"],
            })

        return {
            "text": "\n\n".join(parts),
            "provenance": provenance,
            "tokens_used": self.max_tokens - budget,
            "tokens_budget": self.max_tokens,
        }
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_context_builder.py -v`
Expected: 6 PASS.

- [ ] **Step 5: Commit**

```bash
git add src/microwave_rag/generation/context_builder.py tests/test_context_builder.py
git commit -m "feat(generation): ContextBuilder with parent-fill + formula reverse-index injection"
```

---

## Task 8: Citation extraction

Given the model's answer text and the context provenance, identify which units the answer "used" and produce structured citations including section path and a short snippet.

**Files:**
- Create: `src/microwave_rag/generation/citation.py`
- Create: `tests/test_citation.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_citation.py
from microwave_rag.generation.citation import extract_citations


def _prov(chunk_id, section_path, source_chunk_id=None):
    return {
        "kind": "child",
        "chunk_id": chunk_id,
        "section_path": section_path,
        "source_chunk_id": source_chunk_id or chunk_id,
        "tokens": 100,
    }


def test_explicit_chunk_marker_in_answer():
    """If the answer references [chunk: id] explicitly, that's a citation."""
    answer = "传输线特性阻抗 [chunk: child.abc.000] 由 L 和 C 决定。"
    provenance = [
        _prov("child.abc.000", ["第3章", "3.2 特性阻抗"]),
        _prov("child.def.001", ["第3章", "3.3 反射系数"]),
    ]
    chunks_by_id = {
        "child.abc.000": {"content": "特性阻抗 Z_0 = sqrt(L/C) ...", "id": "child.abc.000"},
        "child.def.001": {"content": "...", "id": "child.def.001"},
    }
    cites = extract_citations(answer, provenance, chunks_by_id)
    assert len(cites) >= 1
    assert any(c["chunk_id"] == "child.abc.000" for c in cites)
    abc = next(c for c in cites if c["chunk_id"] == "child.abc.000")
    assert abc["section_path"] == ["第3章", "3.2 特性阻抗"]
    assert "snippet" in abc


def test_section_reference_in_answer():
    """Answer mentions '第3章 3.2 节' — match by section path."""
    answer = "根据第3章 3.2 特性阻抗节，特性阻抗由几何参数决定。"
    provenance = [
        _prov("c1", ["第3章", "3.2 特性阻抗"]),
        _prov("c2", ["第3章", "3.4 驻波"]),
    ]
    chunks_by_id = {
        "c1": {"id": "c1", "content": "..."},
        "c2": {"id": "c2", "content": "..."},
    }
    cites = extract_citations(answer, provenance, chunks_by_id)
    assert any(c["chunk_id"] == "c1" for c in cites)


def test_fallback_to_all_provenance_when_no_explicit_markers():
    """If the answer has no markers, return all provenance items as citations."""
    answer = "答案文字。"
    provenance = [
        _prov("c1", ["第3章", "3.2"]),
        _prov("c2", ["第3章", "3.3"]),
    ]
    chunks_by_id = {"c1": {"id": "c1", "content": "x"}, "c2": {"id": "c2", "content": "y"}}
    cites = extract_citations(answer, provenance, chunks_by_id)
    # both items returned
    ids = [c["chunk_id"] for c in cites]
    assert "c1" in ids and "c2" in ids


def test_snippet_is_bounded_length():
    answer = "[chunk: c1] foo"
    provenance = [_prov("c1", ["A"])]
    long_content = "x" * 5000
    chunks_by_id = {"c1": {"id": "c1", "content": long_content}}
    cites = extract_citations(answer, provenance, chunks_by_id)
    assert len(cites[0]["snippet"]) <= 220


def test_dedupes_repeated_chunks_in_answer():
    answer = "[chunk: c1] xxx [chunk: c1] yyy"
    provenance = [_prov("c1", ["A"])]
    chunks_by_id = {"c1": {"id": "c1", "content": "ok"}}
    cites = extract_citations(answer, provenance, chunks_by_id)
    assert sum(1 for c in cites if c["chunk_id"] == "c1") == 1
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_citation.py -v`
Expected: ImportError.

- [ ] **Step 3: Write `src/microwave_rag/generation/citation.py`**

```python
from __future__ import annotations
import regex as re


_EXPLICIT_CHUNK_RE = re.compile(r"\[chunk:\s*([0-9A-Za-z._]+)\s*\]")
_SECTION_REF_RE = re.compile(r"第\s*\d+\s*章[^。\n]{0,40}")


def _make_snippet(content: str, max_chars: int = 200) -> str:
    """First N chars of content, ellipsized."""
    s = content.strip()
    if len(s) <= max_chars:
        return s
    return s[:max_chars] + "…"


def extract_citations(
    answer: str,
    provenance: list[dict],
    chunks_by_id: dict[str, dict],
) -> list[dict]:
    """Return a deduped, ordered list of citations with snippets.

    Strategy:
      1. Look for explicit `[chunk: <id>]` markers in answer; map each to provenance.
      2. Look for section-name fragments in answer; match against provenance section_paths.
      3. If neither yields any hits, return the entire provenance list (best-effort).
    """
    cited_ids: list[str] = []

    # 1. Explicit markers
    for m in _EXPLICIT_CHUNK_RE.finditer(answer):
        cid = m.group(1)
        if cid not in cited_ids:
            cited_ids.append(cid)

    # 2. Section-name match (if no explicit markers)
    if not cited_ids:
        section_mentions = list(_SECTION_REF_RE.findall(answer))
        for mention in section_mentions:
            for p in provenance:
                path_str = " ".join(p["section_path"])
                # rough containment: answer mentions a section node from path
                for node in p["section_path"]:
                    if node and node in mention and p["chunk_id"] not in cited_ids:
                        cited_ids.append(p["chunk_id"])
                        break

    # 3. Fallback: all provenance
    if not cited_ids:
        cited_ids = [p["chunk_id"] for p in provenance]

    # Build output, dedupe, preserve order
    by_id = {p["chunk_id"]: p for p in provenance}
    out: list[dict] = []
    seen: set[str] = set()
    for cid in cited_ids:
        if cid in seen:
            continue
        seen.add(cid)
        prov = by_id.get(cid)
        if not prov:
            continue
        chunk = chunks_by_id.get(cid, {})
        out.append({
            "chunk_id": cid,
            "section_path": prov["section_path"],
            "snippet": _make_snippet(chunk.get("content", ""), max_chars=200),
        })
    return out
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_citation.py -v`
Expected: 5 PASS.

- [ ] **Step 5: Commit**

```bash
git add src/microwave_rag/generation/citation.py tests/test_citation.py
git commit -m "feat(generation): citation extraction from answer + provenance"
```

---

## Task 9: AnswerGenerator + system prompt

**Files:**
- Create: `configs/prompts/qa_system.txt`
- Create: `src/microwave_rag/generation/answer_generator.py`
- Create: `tests/test_answer_generator.py`
- Modify: `src/microwave_rag/generation/__init__.py`

- [ ] **Step 1: Write `configs/prompts/qa_system.txt`**

```
你是《微波电子学》教材问答助手。仅基于下方"参考资料"回答用户问题。

要求：
1. 公式严格使用 LaTeX 原样输出，必要时使用 $...$ 或 $$...$$ 包裹，不得改写或简化
2. 每条独立陈述后用 [chunk: <id>] 标注其依据，<id> 来自参考资料中的 [chunk: ...] 标记
3. 若参考资料不足以回答问题，明确说"教材中未直接给出，但可根据 ... 进行推论"或"教材中未提及"
4. 推导题保留分步骤，使用换行清晰呈现
5. 引用章节时使用参考资料的"###"标题路径，如"第3章 3.2 特性阻抗节"
6. 保持中文专业表达

参考资料：

{context}

问题：{query}

回答：
```

- [ ] **Step 2: Write the failing test**

```python
# tests/test_answer_generator.py
from unittest.mock import MagicMock
from microwave_rag.generation.answer_generator import AnswerGenerator


def test_generate_returns_structured_dict():
    llm = MagicMock()
    llm.generate.return_value = "特性阻抗 $Z_0$ 由 L、C 决定 [chunk: c1]。"
    gen = AnswerGenerator(
        llm_client=llm,
        prompt_template="你是助手。{context}\n问题：{query}\n回答：",
        max_tokens=512,
    )
    out = gen.generate(
        query="什么是特性阻抗",
        context_text="### 第3章 3.2\n[chunk: c1]\n特性阻抗 Z0 = sqrt(L/C)",
    )
    assert "answer" in out
    assert "raw" in out
    assert out["answer"].strip() == "特性阻抗 $Z_0$ 由 L、C 决定 [chunk: c1]。"
    llm.generate.assert_called_once()


def test_prompt_template_substitution():
    llm = MagicMock()
    llm.generate.return_value = "ok"
    gen = AnswerGenerator(
        llm_client=llm,
        prompt_template="CTX={context}\nQ={query}",
        max_tokens=10,
    )
    gen.generate(query="QQ", context_text="CC")
    args, kwargs = llm.generate.call_args
    user = kwargs.get("user") or args[1]
    assert "CTX=CC" in user
    assert "Q=QQ" in user


def test_temperature_and_max_tokens_forwarded():
    llm = MagicMock()
    llm.generate.return_value = ""
    gen = AnswerGenerator(
        llm_client=llm, prompt_template="x{context}{query}", max_tokens=2048,
        temperature=0.3,
    )
    gen.generate(query="q", context_text="c")
    args, kwargs = llm.generate.call_args
    assert kwargs["max_tokens"] == 2048
    assert kwargs["temperature"] == 0.3
```

- [ ] **Step 3: Run to verify failure**

Run: `pytest tests/test_answer_generator.py -v`
Expected: ImportError.

- [ ] **Step 4: Write `src/microwave_rag/generation/answer_generator.py`**

```python
from __future__ import annotations
from typing import Protocol


class LLMLike(Protocol):
    def generate(
        self, system: str, user: str, max_tokens: int, temperature: float
    ) -> str: ...


SYSTEM_PROMPT = "你是一名严谨的中文教材问答助手。仅基于参考资料回答。"


class AnswerGenerator:
    def __init__(
        self,
        *,
        llm_client: LLMLike,
        prompt_template: str,
        max_tokens: int = 1024,
        temperature: float = 0.1,
    ) -> None:
        self.llm = llm_client
        self.prompt_template = prompt_template
        self.max_tokens = max_tokens
        self.temperature = temperature

    def generate(self, *, query: str, context_text: str) -> dict:
        user = self.prompt_template.format(context=context_text, query=query)
        raw = self.llm.generate(
            system=SYSTEM_PROMPT,
            user=user,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        return {
            "answer": raw.strip(),
            "raw": raw,
        }
```

- [ ] **Step 5: Update `src/microwave_rag/generation/__init__.py`**

```python
from microwave_rag.generation.ollama_client import OllamaClient, strip_think
from microwave_rag.generation.context_builder import ContextBuilder
from microwave_rag.generation.citation import extract_citations
from microwave_rag.generation.answer_generator import AnswerGenerator

__all__ = [
    "OllamaClient", "strip_think",
    "ContextBuilder", "extract_citations", "AnswerGenerator",
]
```

- [ ] **Step 6: Run tests**

Run: `pytest tests/test_answer_generator.py -v`
Expected: 3 PASS.

- [ ] **Step 7: Commit**

```bash
git add configs/prompts/qa_system.txt src/microwave_rag/generation/ tests/test_answer_generator.py
git commit -m "feat(generation): AnswerGenerator + Chinese QA system prompt"
```

---

## Task 10: QueryPipeline (top-level orchestrator) + chat CLI

**Files:**
- Create: `src/microwave_rag/pipeline/query.py`
- Create: `tests/test_query_pipeline.py`
- Create: `scripts/chat_cli.py`
- Modify: `src/microwave_rag/pipeline/__init__.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_query_pipeline.py
from unittest.mock import MagicMock
from microwave_rag.pipeline.query import QueryPipeline


def test_query_returns_full_structured_output():
    retriever = MagicMock()
    retriever.search.return_value = [
        ("c1", 0.9, {
            "id": "c1", "parent_id": "p1", "content": "特性阻抗 Z_0 = sqrt(L/C)",
            "context_summary": "", "formulas_contained": [], "formulas_referenced": [],
            "section_path": ["第3章", "3.2"], "token_count": 30,
        }),
    ]
    builder = MagicMock()
    builder.build.return_value = {
        "text": "### 第3章 3.2\n[chunk: c1]\n特性阻抗 Z_0 = sqrt(L/C)",
        "provenance": [{
            "kind": "child", "chunk_id": "c1",
            "section_path": ["第3章", "3.2"], "source_chunk_id": "c1", "tokens": 30,
        }],
        "tokens_used": 30, "tokens_budget": 8000,
    }
    generator = MagicMock()
    generator.generate.return_value = {
        "answer": "$Z_0$ 由 L、C 决定 [chunk: c1]。",
        "raw": "$Z_0$ 由 L、C 决定 [chunk: c1]。",
    }

    pipeline = QueryPipeline(
        retriever=retriever, context_builder=builder, generator=generator,
        chunks_by_id={"c1": retriever.search.return_value[0][2]},
    )
    out = pipeline.query("什么是特性阻抗")

    assert out["answer"].startswith("$Z_0$")
    assert isinstance(out["citations"], list)
    assert len(out["citations"]) >= 1
    assert out["citations"][0]["chunk_id"] == "c1"
    assert "trace" in out
    assert out["trace"]["retrieved_count"] == 1
    assert out["trace"]["context_tokens"] == 30


def test_empty_retrieval_short_circuits():
    retriever = MagicMock()
    retriever.search.return_value = []
    builder = MagicMock()
    generator = MagicMock()
    pipeline = QueryPipeline(
        retriever=retriever, context_builder=builder, generator=generator,
        chunks_by_id={},
    )
    out = pipeline.query("不存在的问题")
    assert out["answer"]  # non-empty default fallback
    assert out["citations"] == []
    builder.build.assert_not_called()
    generator.generate.assert_not_called()
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_query_pipeline.py -v`
Expected: ImportError.

- [ ] **Step 3: Write `src/microwave_rag/pipeline/query.py`**

```python
from __future__ import annotations
from typing import Any

from microwave_rag.retrieval.hybrid import HybridRetriever
from microwave_rag.generation.context_builder import ContextBuilder
from microwave_rag.generation.answer_generator import AnswerGenerator
from microwave_rag.generation.citation import extract_citations
from microwave_rag.utils.logger import get_logger

log = get_logger("query_pipeline")


_NO_CONTEXT_MSG = "教材索引中未检索到与该问题相关的内容，无法回答。"


class QueryPipeline:
    def __init__(
        self,
        *,
        retriever: HybridRetriever,
        context_builder: ContextBuilder,
        generator: AnswerGenerator,
        chunks_by_id: dict[str, dict],
    ) -> None:
        self.retriever = retriever
        self.builder = context_builder
        self.generator = generator
        self.chunks_by_id = chunks_by_id

    def query(self, q: str) -> dict[str, Any]:
        retrieved = self.retriever.search(q)
        log.info("retrieved {} chunks for query: {!r}", len(retrieved), q[:60])

        if not retrieved:
            return {
                "answer": _NO_CONTEXT_MSG,
                "citations": [],
                "trace": {
                    "query": q, "retrieved_count": 0, "context_tokens": 0,
                    "retrieval_results": [],
                },
            }

        ctx = self.builder.build(retrieved)
        gen = self.generator.generate(query=q, context_text=ctx["text"])
        cites = extract_citations(gen["answer"], ctx["provenance"], self.chunks_by_id)

        return {
            "answer": gen["answer"],
            "citations": cites,
            "trace": {
                "query": q,
                "retrieved_count": len(retrieved),
                "context_tokens": ctx["tokens_used"],
                "retrieval_results": [
                    {"chunk_id": cid, "score": s, "section_path": p.get("section_path", [])}
                    for cid, s, p in retrieved
                ],
            },
        }
```

- [ ] **Step 4: Update `src/microwave_rag/pipeline/__init__.py`**

```python
from microwave_rag.pipeline.ingest import run_ingest
from microwave_rag.pipeline.query import QueryPipeline

__all__ = ["run_ingest", "QueryPipeline"]
```

- [ ] **Step 5: Run unit tests**

Run: `pytest tests/test_query_pipeline.py -v`
Expected: 2 PASS.

- [ ] **Step 6: Write `scripts/chat_cli.py`** — interactive Q&A loop

```python
"""Interactive CLI Q&A. Loads chunks/parents/formula_index from data/processed,
connects to all running services, and accepts queries on stdin."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

from qdrant_client import QdrantClient

from microwave_rag.utils import load_config, get_logger
from microwave_rag.utils.tokenizer import get_tokenizer
from microwave_rag.indexing import EmbedderClient, BM25Index
from microwave_rag.retrieval import (
    DenseRetriever, SparseRetriever, GraphRetriever,
    HybridRetriever, RerankerClient,
)
from microwave_rag.generation import (
    OllamaClient, ContextBuilder, AnswerGenerator,
)
from microwave_rag.pipeline import QueryPipeline

log = get_logger("chat_cli")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed-dir", required=True,
                    help="dir containing chunks.jsonl, parents.jsonl, formula_index.json")
    ap.add_argument("--collection", default=None)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--chunking", default="configs/chunking.yaml")
    ap.add_argument("--no-graph", action="store_true",
                    help="skip lightrag retrieval (use if storage not built)")
    args = ap.parse_args()

    cfg = load_config(args.config, args.chunking)
    pdir = Path(args.processed_dir)

    chunks = [json.loads(l) for l in (pdir / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    parents = [json.loads(l) for l in (pdir / "parents.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    formula_index = json.loads((pdir / "formula_index.json").read_text(encoding="utf-8"))

    chunks_by_id = {c["id"]: c for c in chunks}
    parents_by_id = {p["id"]: p for p in parents}

    embedder = EmbedderClient(url=cfg.embedding.url)
    if not embedder.healthz():
        sys.exit(f"embedding service not up at {cfg.embedding.url}")
    reranker_client = RerankerClient(url=cfg.reranker.url)
    if not reranker_client.healthz():
        log.warning("reranker not up; will skip reranking")
        reranker_client = None

    qclient = QdrantClient(url=cfg.qdrant.url)
    bm25 = BM25Index.load(cfg.indexing.bm25_path)

    dense = DenseRetriever(
        qdrant_client=qclient, embedder=embedder,
        collection=args.collection or cfg.qdrant.collection,
        dense_dim=cfg.embedding.dim,
    )
    sparse = SparseRetriever(
        qdrant_client=qclient, embedder=embedder,
        collection=args.collection or cfg.qdrant.collection,
        bm25_index=bm25, chunks_by_id=chunks_by_id,
    )

    graph: GraphRetriever | None = None
    if not args.no_graph and Path(cfg.indexing.lightrag_dir).exists():
        llm_for_graph = OllamaClient(host=cfg.llm.host, model_tag=cfg.llm.model_tag, timeout=600)
        graph = GraphRetriever(
            working_dir=cfg.indexing.lightrag_dir,
            llm_client=llm_for_graph, embedder=embedder,
            chunks_by_id=chunks_by_id,
        )

    weights = (
        cfg.retrieval.rrf_weights["dense"],
        cfg.retrieval.rrf_weights["sparse"],
        cfg.retrieval.rrf_weights["graph"],
    )
    retriever = HybridRetriever(
        dense=dense, sparse=sparse, graph=graph, reranker=reranker_client,
        dense_top_k=cfg.retrieval.dense_top_k,
        sparse_top_k=cfg.retrieval.sparse_top_k,
        graph_top_k=cfg.retrieval.graph_top_k,
        rrf_k=cfg.retrieval.rrf_k, weights=weights,
        rerank_pool=cfg.retrieval.rerank_pool,
        rerank_top_n=cfg.retrieval.rerank_top_n,
    )

    tokenizer = get_tokenizer(cfg.tokenizer.hf_repo, cfg.tokenizer.cache_dir)
    builder = ContextBuilder(
        parents_by_id=parents_by_id, chunks_by_id=chunks_by_id,
        formula_index=formula_index, tokenizer=tokenizer,
        max_tokens=cfg.llm.context_window - cfg.llm.num_predict - 200,
    )

    llm = OllamaClient(host=cfg.llm.host, model_tag=cfg.llm.model_tag, timeout=600)
    prompt_template = Path("configs/prompts/qa_system.txt").read_text(encoding="utf-8")
    generator = AnswerGenerator(
        llm_client=llm, prompt_template=prompt_template,
        max_tokens=cfg.llm.num_predict, temperature=cfg.llm.temperature,
    )

    pipeline = QueryPipeline(
        retriever=retriever, context_builder=builder, generator=generator,
        chunks_by_id=chunks_by_id,
    )

    print("=== microwave-rag chat (Ctrl+C to exit) ===")
    while True:
        try:
            q = input("\n问题> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye.")
            break
        if not q:
            continue
        try:
            out = pipeline.query(q)
            print(f"\n回答：\n{out['answer']}")
            print("\n引用：")
            for c in out["citations"]:
                path = " > ".join(c["section_path"])
                print(f"  - [{path}] {c['snippet']}")
            print(f"\n[trace: 检索 {out['trace']['retrieved_count']} 个片段, "
                  f"上下文 {out['trace']['context_tokens']} tokens]")
        except Exception as e:
            log.error("query failed: {}", e)


if __name__ == "__main__":
    main()
```

- [ ] **Step 7: Run full regression**

Run: `pytest -m "not integration" -v`
Expected: 112 (prior) + 5 (T1) + 3 (T2) + 4 (T3) + 4 (T4) + 6 (T5) + 4 (T6) + 6 (T7) + 5 (T8) + 3 (T9) + 2 (T10) = 154 PASS (cumulative count after all tasks T1–T10).

If this is checked at task end you may have a different number depending on how far you are; the key check is "no failures, no regressions".

- [ ] **Step 8: Commit**

```bash
git add src/microwave_rag/pipeline/ tests/test_query_pipeline.py scripts/chat_cli.py
git commit -m "feat(pipeline): QueryPipeline orchestrator + interactive chat CLI"
```

---

## Task 11: FastAPI `/query` endpoint

**Files:**
- Create: `app/api.py`
- Create: `tests/test_api.py`
- Create: `scripts/start_api.ps1`
- Create: `app/__init__.py` (empty)

- [ ] **Step 1: Write `app/__init__.py`**

```python
```

(empty file, marks `app` as a package)

- [ ] **Step 2: Write the failing test**

```python
# tests/test_api.py
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient
from app.api import build_app


def test_query_endpoint_returns_structured_response():
    pipeline = MagicMock()
    pipeline.query.return_value = {
        "answer": "答案 [chunk: c1]",
        "citations": [{
            "chunk_id": "c1",
            "section_path": ["第3章", "3.2"],
            "snippet": "原文片段",
        }],
        "trace": {"query": "q", "retrieved_count": 5, "context_tokens": 800, "retrieval_results": []},
    }
    app = build_app(pipeline=pipeline)
    client = TestClient(app)
    resp = client.post("/query", json={"query": "什么是特性阻抗"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "答案 [chunk: c1]"
    assert body["citations"][0]["chunk_id"] == "c1"
    assert body["trace"]["retrieved_count"] == 5
    pipeline.query.assert_called_once_with("什么是特性阻抗")


def test_healthz_endpoint():
    pipeline = MagicMock()
    app = build_app(pipeline=pipeline)
    client = TestClient(app)
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_query_validation_rejects_empty():
    pipeline = MagicMock()
    app = build_app(pipeline=pipeline)
    client = TestClient(app)
    resp = client.post("/query", json={"query": ""})
    assert resp.status_code == 422
```

- [ ] **Step 3: Run to verify failure**

Run: `pytest tests/test_api.py -v`
Expected: ImportError on `app.api`.

- [ ] **Step 4: Write `app/api.py`**

```python
from __future__ import annotations
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient

from microwave_rag.utils import load_config, get_logger
from microwave_rag.utils.tokenizer import get_tokenizer
from microwave_rag.indexing import EmbedderClient, BM25Index
from microwave_rag.retrieval import (
    DenseRetriever, SparseRetriever, GraphRetriever,
    HybridRetriever, RerankerClient,
)
from microwave_rag.generation import OllamaClient, ContextBuilder, AnswerGenerator
from microwave_rag.pipeline import QueryPipeline

log = get_logger("api")


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)


class Citation(BaseModel):
    chunk_id: str
    section_path: list[str]
    snippet: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
    trace: dict[str, Any]


def build_app(*, pipeline: QueryPipeline) -> FastAPI:
    app = FastAPI(title="microwave-rag API")

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/query", response_model=QueryResponse)
    def query(req: QueryRequest) -> QueryResponse:
        out = pipeline.query(req.query)
        return QueryResponse(**out)

    return app


def build_app_from_config(
    *,
    processed_dir: str,
    collection: str | None = None,
    config_path: str = "configs/default.yaml",
    chunking_path: str = "configs/chunking.yaml",
    use_graph: bool = True,
) -> FastAPI:
    cfg = load_config(config_path, chunking_path)
    pdir = Path(processed_dir)

    chunks = [json.loads(l) for l in (pdir / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    parents = [json.loads(l) for l in (pdir / "parents.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    formula_index = json.loads((pdir / "formula_index.json").read_text(encoding="utf-8"))

    chunks_by_id = {c["id"]: c for c in chunks}
    parents_by_id = {p["id"]: p for p in parents}

    embedder = EmbedderClient(url=cfg.embedding.url)
    reranker_client = RerankerClient(url=cfg.reranker.url)
    if not reranker_client.healthz():
        log.warning("reranker not up; running without reranker")
        reranker_client = None

    qclient = QdrantClient(url=cfg.qdrant.url)
    bm25 = BM25Index.load(cfg.indexing.bm25_path)

    dense = DenseRetriever(
        qdrant_client=qclient, embedder=embedder,
        collection=collection or cfg.qdrant.collection, dense_dim=cfg.embedding.dim,
    )
    sparse = SparseRetriever(
        qdrant_client=qclient, embedder=embedder,
        collection=collection or cfg.qdrant.collection,
        bm25_index=bm25, chunks_by_id=chunks_by_id,
    )

    graph: GraphRetriever | None = None
    if use_graph and Path(cfg.indexing.lightrag_dir).exists():
        graph_llm = OllamaClient(host=cfg.llm.host, model_tag=cfg.llm.model_tag, timeout=600)
        graph = GraphRetriever(
            working_dir=cfg.indexing.lightrag_dir,
            llm_client=graph_llm, embedder=embedder,
            chunks_by_id=chunks_by_id,
        )

    weights = (
        cfg.retrieval.rrf_weights["dense"],
        cfg.retrieval.rrf_weights["sparse"],
        cfg.retrieval.rrf_weights["graph"],
    )
    retriever = HybridRetriever(
        dense=dense, sparse=sparse, graph=graph, reranker=reranker_client,
        dense_top_k=cfg.retrieval.dense_top_k, sparse_top_k=cfg.retrieval.sparse_top_k,
        graph_top_k=cfg.retrieval.graph_top_k,
        rrf_k=cfg.retrieval.rrf_k, weights=weights,
        rerank_pool=cfg.retrieval.rerank_pool, rerank_top_n=cfg.retrieval.rerank_top_n,
    )

    tokenizer = get_tokenizer(cfg.tokenizer.hf_repo, cfg.tokenizer.cache_dir)
    builder = ContextBuilder(
        parents_by_id=parents_by_id, chunks_by_id=chunks_by_id,
        formula_index=formula_index, tokenizer=tokenizer,
        max_tokens=cfg.llm.context_window - cfg.llm.num_predict - 200,
    )

    llm = OllamaClient(host=cfg.llm.host, model_tag=cfg.llm.model_tag, timeout=600)
    prompt_template = Path("configs/prompts/qa_system.txt").read_text(encoding="utf-8")
    generator = AnswerGenerator(
        llm_client=llm, prompt_template=prompt_template,
        max_tokens=cfg.llm.num_predict, temperature=cfg.llm.temperature,
    )

    pipeline = QueryPipeline(
        retriever=retriever, context_builder=builder, generator=generator,
        chunks_by_id=chunks_by_id,
    )
    return build_app(pipeline=pipeline)


# Default app for `uvicorn app.api:app`
app: FastAPI | None = None


def _build_default() -> FastAPI:
    import os
    return build_app_from_config(
        processed_dir=os.environ.get("PROCESSED_DIR", "data/processed/demo"),
        collection=os.environ.get("QDRANT_COLLECTION"),
        use_graph=os.environ.get("USE_GRAPH", "0") == "1",
    )


# Lazy build at import time only if PROCESSED_DIR is set; otherwise tests can
# call build_app() directly with a mock pipeline.
import os as _os
if _os.environ.get("PROCESSED_DIR"):
    app = _build_default()
```

- [ ] **Step 5: Run tests**

Run: `pytest tests/test_api.py -v`
Expected: 3 PASS.

- [ ] **Step 6: Write `scripts/start_api.ps1`**

```powershell
# Start the FastAPI /query server.
# Run this in its own PowerShell window. Ctrl+C to stop.
#
# Required: PROCESSED_DIR env var pointing to dir with chunks.jsonl etc.
# Optional: QDRANT_COLLECTION (default: microwave_rag), USE_GRAPH=1 to enable lightrag.

$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectRoot = Split-Path -Parent $scriptDir
Set-Location $projectRoot

if (-not $env:PROCESSED_DIR) { $env:PROCESSED_DIR = "data\processed\demo" }
if (-not $env:USE_GRAPH) { $env:USE_GRAPH = "0" }
$env:HF_HOME = "$projectRoot\.cache\hf"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"

Write-Host "[start_api] PROCESSED_DIR = $env:PROCESSED_DIR"
Write-Host "[start_api] USE_GRAPH = $env:USE_GRAPH"
Write-Host "[start_api] starting FastAPI at http://0.0.0.0:8080 ..." -ForegroundColor Cyan
uvicorn app.api:app --host 0.0.0.0 --port 8080
```

- [ ] **Step 7: Commit**

```bash
git add app/ scripts/start_api.ps1 tests/test_api.py
git commit -m "feat(api): FastAPI /query endpoint with TestClient unit tests"
```

---

## Task 12: Minimal Streamlit demo

**Files:**
- Create: `app/ui_streamlit.py`
- Create: `scripts/start_ui.ps1`
- Modify: `pyproject.toml`

- [ ] **Step 1: Add streamlit to deps**

Locate `dependencies = [...]` in `pyproject.toml`. Add at the end of the list (alphabetic doesn't matter for runtime):

```toml
    "streamlit>=1.36",
```

Run: `pip install -e .[dev] -i https://pypi.tuna.tsinghua.edu.cn/simple`

- [ ] **Step 2: Write `app/ui_streamlit.py`**

```python
"""Minimal Streamlit demo for microwave-rag.

Connects to the FastAPI server (default http://localhost:8080) and offers a
single-page Q&A box with answer + citations rendered. Supports KaTeX math via
streamlit's native st.markdown(latex=True).

Run: streamlit run app/ui_streamlit.py
"""
from __future__ import annotations
import os
import requests
import streamlit as st


API_URL = os.environ.get("MWRAG_API_URL", "http://localhost:8080")


st.set_page_config(page_title="微波电子学 RAG 问答", layout="wide")
st.title("微波电子学教材问答")
st.caption(f"API: {API_URL}")

# Session state for query history (last 5)
if "history" not in st.session_state:
    st.session_state.history = []

with st.form("query_form", clear_on_submit=False):
    query = st.text_area(
        "请输入您的问题",
        placeholder="例如：什么是传输线的特性阻抗？",
        height=80,
    )
    submitted = st.form_submit_button("提问", use_container_width=False)

if submitted and query.strip():
    with st.spinner("正在检索并生成回答..."):
        try:
            r = requests.post(
                f"{API_URL}/query",
                json={"query": query.strip()},
                timeout=300,
            )
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            st.error(f"请求失败：{e}")
            st.stop()

    # Cache result in history
    st.session_state.history.insert(0, {"query": query.strip(), "data": data})
    st.session_state.history = st.session_state.history[:5]

# Render most recent
if st.session_state.history:
    latest = st.session_state.history[0]
    st.subheader("回答")
    # st.markdown handles inline $...$ and block $$...$$ via KaTeX automatically
    st.markdown(latest["data"]["answer"])

    st.subheader("引用")
    for cite in latest["data"]["citations"]:
        path = " > ".join(cite["section_path"])
        with st.expander(f"📖 {path}"):
            st.write(cite["snippet"])
            st.caption(f"chunk_id: {cite['chunk_id']}")

    with st.expander("⚙️ Trace（调试信息）"):
        st.json(latest["data"]["trace"])

    if len(st.session_state.history) > 1:
        st.divider()
        st.caption("历史问题（点击展开）")
        for past in st.session_state.history[1:]:
            with st.expander(past["query"][:60]):
                st.markdown(past["data"]["answer"])
```

- [ ] **Step 3: Write `scripts/start_ui.ps1`**

```powershell
# Start the Streamlit UI. Run after start_api.ps1 is up.
$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectRoot = Split-Path -Parent $scriptDir
Set-Location $projectRoot

if (-not $env:MWRAG_API_URL) { $env:MWRAG_API_URL = "http://localhost:8080" }
Write-Host "[start_ui] MWRAG_API_URL = $env:MWRAG_API_URL"
Write-Host "[start_ui] starting Streamlit at http://localhost:8501 ..." -ForegroundColor Cyan
streamlit run app/ui_streamlit.py --server.port 8501 --server.headless true
```

- [ ] **Step 4: Manual verification (no automated test for Streamlit UI)**

Reasonable manual smoke after the API server is up:

```powershell
# Window 1: API
powershell -ExecutionPolicy Bypass -File .\scripts\start_api.ps1

# Window 2: UI
powershell -ExecutionPolicy Bypass -File .\scripts\start_ui.ps1
```

Then in browser: `http://localhost:8501`. Type "什么是特性阻抗" → submit → see answer + citations.

- [ ] **Step 5: Commit**

```bash
git add app/ui_streamlit.py scripts/start_ui.ps1 pyproject.toml
git commit -m "feat(ui): minimal Streamlit demo for /query"
```

---

## Acceptance

After all 12 tasks:

- ✅ `pytest -m "not integration" -v` — all green, ~157 tests pass (112 prior + 45 new: T1-T10 add 42 unit + T11 adds 3 = 45)
- ✅ `pytest -m integration -v` against running services — all green (5 prior + 1 reranker integration = 6)
- ✅ End-to-end CLI: `python scripts/chat_cli.py --processed-dir data/processed/demo --no-graph` accepts queries and returns answers with citations
- ✅ End-to-end API: `POST /query` returns structured `{answer, citations, trace}` for any well-formed input
- ✅ End-to-end UI: Streamlit page renders answer with KaTeX-rendered formulas and section citations
- ✅ With LightRAG storage built, `--no-graph` flag removed and graph retrieval contributes to answers (qualitative — verifiable on multi-hop questions)

## Out of scope (deferred to Plan C — Stage 5 evaluation)

- Evaluation set construction (5 levels, Demo 40 questions)
- Retrieval metrics (Hit@k, MRR, nDCG)
- RAGAs faithfulness / answer_relevancy / context_precision/recall
- 6-axis ablation experiments (chunking / retrieval paths / contextual / reranker / quantization / context window)
- Manual evaluation report

## Out of scope (deferred to Plan D — frontend polish)

- Multi-user sessions
- Query history persistence
- Bookmark / save answers
- Export to markdown
- Theme switching
- Mobile responsive layout
