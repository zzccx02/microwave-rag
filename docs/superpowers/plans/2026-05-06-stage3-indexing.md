# Stage 3 — Indexing (Vector + Sparse + LightRAG) + Non-Leaf Intro Fix Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Take the chunks.jsonl + parents.jsonl + formula_index.json produced by Stage 0-2 ingest, and populate three parallel retrieval indices (Qdrant dense+sparse, BM25, LightRAG knowledge graph). Also fix the T18-discovered bug where content directly under non-leaf section headings was being dropped from chunking.

**Architecture:** Bug fix first (chunking schema), then three index builders that consume `chunks.jsonl` independently. EmbedderClient and OllamaClient (already built in Stage 0-2) talk to local FastAPI/Ollama services. Each index has a CLI script. A top-level orchestrator script chains chunking + all three index builds.

**Tech Stack:** qdrant-client (dense+sparse), rank-bm25 + jieba (BM25 with formula-aware tokenization), lightrag-hku (knowledge graph), httpx (services), pickle (BM25 persistence).

**Aligned spec:** `docs/specs/2026-05-05-microwave-rag-design.md` v1.2 §7 (indexing) + §6.5 (chunk schema).

**Prerequisites at execution time:**
- Ollama running with `deepseek-r1:14b` pulled (verified during Stage 0-2)
- Docker Desktop for Windows installed and running (qdrant + bge-m3 + reranker services come up via `docker compose up -d`)
- bge-m3 embedding service reachable at `http://localhost:8001/healthz`
- Qdrant reachable at `http://localhost:6333/healthz`

If Docker is not yet installed, T2-T3 can write code but smoke tests requiring services will skip with a documented concern.

---

## File Structure

```
microwave-rag/
├── pyproject.toml                                # MODIFY: add qdrant-client, rank-bm25, lightrag deps
├── configs/
│   └── default.yaml                              # MODIFY: add qdrant.collection, indexing.bm25_path, indexing.lightrag_dir
├── src/microwave_rag/
│   ├── chunking/
│   │   └── schema.py                             # MODIFY (T1): add _effective_leaves
│   └── indexing/                                 # NEW package
│       ├── __init__.py
│       ├── embedder_client.py                    # NEW (T2)
│       ├── qdrant_store.py                       # NEW (T3)
│       ├── bm25_index.py                         # NEW (T4)
│       ├── lightrag_zh_config.py                 # NEW (T5): entity types + Chinese few-shot
│       └── lightrag_builder.py                   # NEW (T6)
├── scripts/
│   ├── 03_build_vector.py                        # NEW (T7)
│   ├── 04_build_bm25.py                          # NEW (T7)
│   ├── 05_build_lightrag.py                      # NEW (T7)
│   └── 99_full_ingest.py                         # NEW (T8): chunking + all 3 indices
└── tests/
    ├── test_non_leaf_intros.py                   # NEW (T1)
    ├── test_embedder_client.py                   # NEW (T2)
    ├── test_qdrant_store.py                      # NEW (T3)
    ├── test_bm25_index.py                        # NEW (T4)
    ├── test_lightrag_zh_config.py                # NEW (T5)
    ├── test_lightrag_builder.py                  # NEW (T6)
    └── test_full_ingest_smoke.py                 # NEW (T9)
```

---

## Task 1: Fix non-leaf section content (chunking bug)

**Bug discovered in T18:** `chunking/schema.py:_leaves()` only emits leaf SectionNodes. A section like `## § 3.7` that has subsections `### § 3.7.1`, `### § 3.7.2` will skip any text between the `## § 3.7` heading and the first `###` subsection. That intro text gets dropped from chunks.

**Fix:** introduce `_effective_leaves(sections, md)` that returns:
1. All original leaves (sections with no children)
2. Plus a "pseudo-leaf" for any non-leaf section that has non-trivial intro content before its first child's char_range start

The pseudo-leaf has the parent's title and level, but `char_range = (parent.char_range[0], first_child.char_range[0])`. Its slug/path is identical to the parent's, but it gets a distinct `parent_id` suffix `.intro`.

**Files:**
- Modify: `src/microwave_rag/chunking/schema.py`
- Create: `tests/test_non_leaf_intros.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_non_leaf_intros.py
from microwave_rag.preprocessing import parse_structure
from microwave_rag.chunking.schema import build_chunks


class FakeTok:
    def encode(self, s, add_special_tokens=False):
        return list(range(len(s)))


def test_non_leaf_intro_becomes_pseudo_leaf():
    """A `## Section` with intro text before `### Subsection` must produce a
    parent chunk for that intro, not drop it."""
    md = (
        "# 第一章 概论\n\n"
        "## 1.1 引言\n\n"
        "这是 1.1 节的引言段落，必须被切块。它不属于任何子节。\n"
        "继续讨论。\n\n"
        "### 1.1.1 子节\n\n"
        "子节内容。\n\n"
        "## 1.2 结论\n\n"
        "结论内容。\n"
    )
    sections = parse_structure(md)
    parents, _ = build_chunks(
        md=md,
        sections=sections,
        tokenizer=FakeTok(),
        target_tokens=200,
        max_tokens=400,
        min_tokens=10,
    )
    parent_paths_last = [p.section_path[-1] for p in parents]
    # Three leaves: 1.1 (pseudo-leaf for intro), 1.1.1 (real leaf), 1.2 (real leaf)
    assert parent_paths_last.count("1.1 引言") == 1, f"got {parent_paths_last}"
    assert "1.1.1 子节" in parent_paths_last
    assert "1.2 结论" in parent_paths_last


def test_pseudo_leaf_content_excludes_subsection_text():
    """The pseudo-leaf's content must STOP before the first subsection."""
    md = (
        "# 章\n\n"
        "## 节\n\n"
        "intro text only\n\n"
        "### 子节\n\n"
        "subsection text\n"
    )
    sections = parse_structure(md)
    parents, _ = build_chunks(
        md=md, sections=sections, tokenizer=FakeTok(),
        target_tokens=100, max_tokens=200, min_tokens=5,
    )
    pseudo = next(p for p in parents if p.section_path[-1] == "节")
    assert "intro text only" in pseudo.content
    assert "subsection text" not in pseudo.content


def test_pseudo_leaf_id_distinct_from_real_subsection():
    """The pseudo-leaf parent_id must not collide with any real-leaf parent_id."""
    md = (
        "# 章\n\n"
        "## 节\n\n"
        "intro\n\n"
        "### 子节\n\n"
        "child\n"
    )
    sections = parse_structure(md)
    parents, _ = build_chunks(
        md=md, sections=sections, tokenizer=FakeTok(),
        target_tokens=100, max_tokens=200, min_tokens=5,
    )
    ids = [p.id for p in parents]
    assert len(ids) == len(set(ids)), f"duplicate parent ids: {ids}"


def test_section_with_no_intro_does_not_emit_pseudo_leaf():
    """If a non-leaf section has nothing between heading and first child
    (only a blank line), no pseudo-leaf is emitted."""
    md = (
        "# 章\n\n"
        "## 节\n\n"
        "### 子节\n\n"
        "content\n"
    )
    sections = parse_structure(md)
    parents, _ = build_chunks(
        md=md, sections=sections, tokenizer=FakeTok(),
        target_tokens=100, max_tokens=200, min_tokens=5,
    )
    titles = [p.section_path[-1] for p in parents]
    # Only the real leaf
    assert titles == ["子节"]


def test_real_chapter_has_more_chunks_after_fix(fixtures_dir):
    """Regression: prepare_md + build_chunks on real_excerpt.md (which has
    intro paragraphs at multiple non-leaf sections) emits MORE parents
    than the bare leaf-only count."""
    from microwave_rag.preprocessing import prepare_md, parse_structure
    raw = (fixtures_dir / "real_excerpt.md").read_text(encoding="utf-8")
    out = prepare_md(raw)
    sections = parse_structure(out)
    parents, _ = build_chunks(
        md=out, sections=sections, tokenizer=FakeTok(),
        target_tokens=400, max_tokens=1500, min_tokens=80,
    )
    # The fixture has chapter (## 第三章) and two leaf-style sections (### § 3.1, ### § 3.2)
    # After heading-shift in prepare_md, chapter becomes #, sections become ##.
    # Chapter has intro text "前面已指出..." between # 第三章 heading and first ## § 3.1 ->
    # one pseudo-leaf. Plus two real leaves. Expect 3 parents.
    assert len(parents) >= 3
    titles = [p.section_path[-1] for p in parents]
    # Chapter intro pseudo-leaf has the chapter title
    assert any("第三章" in t for t in titles)
```

- [ ] **Step 2: Run test to verify failure**

Run: `pytest tests/test_non_leaf_intros.py -v`
Expected: 5 FAILs — the current `_leaves` skips non-leaf sections entirely, so `1.1 引言` doesn't appear in `parents`.

- [ ] **Step 3: Modify `src/microwave_rag/chunking/schema.py`**

Locate the existing `_leaves` function. Below it, add:

```python
def _effective_leaves(sections: list[SectionNode], md: str) -> list[tuple[SectionNode, str]]:
    """Yield (node, suffix) pairs for chunking-eligible sections.

    For each section node, returns:
      - (node, "") if node is a leaf (no children)
      - (pseudo_node, ".intro") for a non-leaf node IFF it has non-trivial
        text content between its heading line and its first child's start
      - Recurses into children regardless

    The suffix is appended to the parent_id slug so pseudo-leaves don't
    collide with their child-leaves' ids.
    """
    out: list[tuple[SectionNode, str]] = []

    def has_intro(n: SectionNode) -> bool:
        if not n.children:
            return False
        first_child_start = n.children[0].char_range[0]
        intro = md[n.char_range[0]:first_child_start]
        # Strip the heading line itself
        nl = intro.find("\n")
        body = intro[nl + 1:] if nl >= 0 else ""
        return bool(body.strip())

    def walk(n: SectionNode) -> None:
        if not n.children:
            out.append((n, ""))
            return
        if has_intro(n):
            first_child_start = n.children[0].char_range[0]
            pseudo = SectionNode(
                title=n.title,
                level=n.level,
                char_range=(n.char_range[0], first_child_start),
                children=[],
                parent=n.parent,
            )
            out.append((pseudo, ".intro"))
        for c in n.children:
            walk(c)

    for r in sections:
        walk(r)
    return out
```

Then in `build_chunks`, replace the line `for leaf in _leaves(sections):` with:

```python
    for leaf, suffix in _effective_leaves(sections, md):
```

And modify the slug computation directly below it. Find the existing line:

```python
        slug = _slug(path)
        parent_id = f"parent.{slug}"
```

Change to:

```python
        slug = _slug(path) + suffix
        parent_id = f"parent.{slug}"
```

(The child IDs are derived from `slug`, so they automatically pick up the `.intro` suffix and stay collision-free.)

- [ ] **Step 4: Run tests to verify pass**

Run: `pytest tests/test_non_leaf_intros.py -v`
Expected: 5 PASS.

Run: `pytest -m "not integration" -v`
Expected: 84 + 5 = 89 PASS, 2 deselected. **No prior tests should regress** — the existing `_leaves` callsite is gone, but `_effective_leaves` is a strict superset.

If any prior tests fail, the most likely cause is `tests/test_chunk_schema.py::test_chunk_ids_are_deterministic_and_unique` — debug by inspecting the new IDs.

- [ ] **Step 5: Commit**

```bash
git add src/microwave_rag/chunking/schema.py tests/test_non_leaf_intros.py
git commit -m "fix(chunking): emit pseudo-leaf parents for non-leaf section intro text"
```

---

## Task 2: EmbedderClient (HTTP client for bge-m3 service)

**Files:**
- Create: `src/microwave_rag/indexing/__init__.py`
- Create: `src/microwave_rag/indexing/embedder_client.py`
- Create: `tests/test_embedder_client.py`
- Modify: `pyproject.toml` (add deps)

- [ ] **Step 1: Add deps to `pyproject.toml`**

Locate the `dependencies = [...]` block in `pyproject.toml`. Add the following entries (alphabetically among existing):

```toml
    "qdrant-client>=1.10",
    "rank-bm25>=0.2.2",
    "lightrag-hku>=1.4.16",
```

Run: `pip install -e .[dev]`
Expected: `Successfully installed ...`. The user has already verified this install works against `lightrag-hku 1.4.16` (built from HKUDS/LightRAG GitHub commit `568c0077`, available on PyPI as `lightrag-hku`).

- [ ] **Step 2: Write the failing test**

```python
# tests/test_embedder_client.py
from unittest.mock import patch, MagicMock
import pytest
from microwave_rag.indexing.embedder_client import EmbedderClient


def test_embed_returns_dense_and_sparse():
    fake_response = {
        "dense": [[0.1, 0.2, 0.3]],
        "sparse": [{"123": 0.5, "456": 0.3}],
    }
    with patch("httpx.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client_cls.return_value.__enter__.return_value = mock_client
        mock_response = MagicMock()
        mock_response.json.return_value = fake_response
        mock_response.raise_for_status = MagicMock()
        mock_client.post.return_value = mock_response

        client = EmbedderClient(url="http://fake:8001")
        out = client.embed(["text"])

    assert out == fake_response
    # Verify we POST'd to /embed with right body
    mock_client.post.assert_called_once()
    args, kwargs = mock_client.post.call_args
    assert args[0].endswith("/embed")
    assert kwargs["json"]["texts"] == ["text"]
    assert kwargs["json"]["return_dense"] is True
    assert kwargs["json"]["return_sparse"] is True


def test_url_trailing_slash_stripped():
    client = EmbedderClient(url="http://x:8001/")
    assert client.url == "http://x:8001"


def test_healthz_returns_false_on_error():
    with patch("httpx.get", side_effect=Exception("boom")):
        client = EmbedderClient(url="http://nowhere")
        assert client.healthz() is False


@pytest.mark.integration
def test_embed_against_live_service(app_config):
    """Live service must be running on app_config.embedding.url."""
    client = EmbedderClient(url=app_config.embedding.url)
    assert client.healthz()
    out = client.embed(["微波"])
    assert "dense" in out and "sparse" in out
    assert len(out["dense"]) == 1
    assert len(out["dense"][0]) == app_config.embedding.dim
```

- [ ] **Step 3: Run to verify failure**

Run: `pytest tests/test_embedder_client.py -m "not integration" -v`
Expected: ImportError on `EmbedderClient`.

- [ ] **Step 4: Write `src/microwave_rag/indexing/__init__.py`**

```python
from microwave_rag.indexing.embedder_client import EmbedderClient

__all__ = ["EmbedderClient"]
```

- [ ] **Step 5: Write `src/microwave_rag/indexing/embedder_client.py`**

```python
from __future__ import annotations
from typing import Any
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential


class EmbedderClient:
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
    def embed(
        self,
        texts: list[str],
        return_dense: bool = True,
        return_sparse: bool = True,
        max_length: int = 8192,
    ) -> dict[str, Any]:
        payload = {
            "texts": texts,
            "return_dense": return_dense,
            "return_sparse": return_sparse,
            "max_length": max_length,
        }
        with httpx.Client(timeout=self.timeout) as c:
            r = c.post(f"{self.url}/embed", json=payload)
            r.raise_for_status()
            return r.json()
```

- [ ] **Step 6: Run tests**

Run: `pytest tests/test_embedder_client.py -m "not integration" -v`
Expected: 3 PASS.

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml src/microwave_rag/indexing/ tests/test_embedder_client.py
git commit -m "feat(indexing): EmbedderClient HTTP wrapper for bge-m3 service"
```

---

## Task 3: QdrantStore (dense + sparse)

**Files:**
- Create: `src/microwave_rag/indexing/qdrant_store.py`
- Modify: `src/microwave_rag/indexing/__init__.py`
- Create: `tests/test_qdrant_store.py`
- Modify: `configs/default.yaml`

- [ ] **Step 1: Add to `configs/default.yaml`**

After the `reranker:` block, append:

```yaml
qdrant:
  url: http://localhost:6333
  collection: microwave_rag
  dense_dim: 1024
```

- [ ] **Step 2: Add `QdrantConfig` to `src/microwave_rag/utils/config.py`**

After the existing `class RerankerConfig(BaseModel): ...`, add:

```python
class QdrantConfig(BaseModel):
    url: str = "http://localhost:6333"
    collection: str = "microwave_rag"
    dense_dim: int = 1024
```

In `class AppConfig(BaseSettings):` add a field:

```python
    qdrant: QdrantConfig = QdrantConfig()
```

- [ ] **Step 3: Write the failing test**

```python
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
```

- [ ] **Step 4: Run to verify failure**

Run: `pytest tests/test_qdrant_store.py -m "not integration" -v`
Expected: ImportError.

- [ ] **Step 5: Write `src/microwave_rag/indexing/qdrant_store.py`**

```python
from __future__ import annotations
import uuid
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    SparseIndexParams,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from microwave_rag.indexing.embedder_client import EmbedderClient


_NAMESPACE = uuid.UUID("12345678-1234-5678-1234-567812345678")


def chunk_id_to_uuid(chunk_id: str) -> str:
    """Map a string chunk id (e.g. 'child.abc123.000') to a stable UUID."""
    return str(uuid.uuid5(_NAMESPACE, chunk_id))


class QdrantStore:
    def __init__(self, url: str, collection: str, dense_dim: int = 1024) -> None:
        self.client = QdrantClient(url=url)
        self.collection = collection
        self.dense_dim = dense_dim

    def ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            return
        self.client.create_collection(
            self.collection,
            vectors_config={
                "dense": VectorParams(size=self.dense_dim, distance=Distance.COSINE)
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(index=SparseIndexParams())
            },
        )

    def upsert_chunks(
        self,
        chunks: list[dict],
        *,
        embedder: EmbedderClient,
        batch_size: int = 16,
    ) -> int:
        n = 0
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            texts = [
                (c.get("context_summary") or "") + "\n" + c["content"]
                for c in batch
            ]
            out = embedder.embed(texts, return_dense=True, return_sparse=True)
            points: list[PointStruct] = []
            for j, c in enumerate(batch):
                sparse_dict = out["sparse"][j]
                indices = [int(k) for k in sparse_dict.keys()]
                values = [float(v) for v in sparse_dict.values()]
                points.append(
                    PointStruct(
                        id=chunk_id_to_uuid(c["id"]),
                        payload=c,
                        vector={
                            "dense": out["dense"][j],
                            "sparse": SparseVector(indices=indices, values=values),
                        },
                    )
                )
            self.client.upsert(self.collection, points=points)
            n += len(points)
        return n
```

- [ ] **Step 6: Update `src/microwave_rag/indexing/__init__.py`**

```python
from microwave_rag.indexing.embedder_client import EmbedderClient
from microwave_rag.indexing.qdrant_store import QdrantStore, chunk_id_to_uuid

__all__ = ["EmbedderClient", "QdrantStore", "chunk_id_to_uuid"]
```

- [ ] **Step 7: Run tests**

Run: `pytest tests/test_qdrant_store.py -m "not integration" -v`
Expected: 5 PASS.

- [ ] **Step 8: Commit**

```bash
git add src/microwave_rag/indexing/ tests/test_qdrant_store.py configs/default.yaml src/microwave_rag/utils/config.py
git commit -m "feat(indexing): QdrantStore with dense+sparse vector upsert"
```

---

## Task 4: BM25Index (jieba + formula-aware)

**Files:**
- Create: `src/microwave_rag/indexing/bm25_index.py`
- Modify: `src/microwave_rag/indexing/__init__.py`
- Create: `tests/test_bm25_index.py`
- Modify: `configs/default.yaml`

- [ ] **Step 1: Add to `configs/default.yaml`**

After the `qdrant:` block, append:

```yaml
indexing:
  bm25_path: data/processed/bm25_index.pkl
  lightrag_dir: data/processed/lightrag_storage
```

- [ ] **Step 2: Add `IndexingConfig` to `src/microwave_rag/utils/config.py`**

```python
class IndexingConfig(BaseModel):
    bm25_path: str = "data/processed/bm25_index.pkl"
    lightrag_dir: str = "data/processed/lightrag_storage"
```

In `AppConfig`:

```python
    indexing: IndexingConfig = IndexingConfig()
```

- [ ] **Step 3: Write the failing test**

```python
# tests/test_bm25_index.py
from pathlib import Path
import pytest
from microwave_rag.indexing.bm25_index import (
    BM25Index,
    tokenize_for_bm25,
)


def test_tokenize_simple_chinese():
    tokens = tokenize_for_bm25("这是测试文本")
    assert "测试" in tokens or "测试文本" in "".join(tokens)


def test_tokenize_preserves_display_formula_as_atom():
    text = "前文 $$ Z_0 = \\sqrt{L/C} $$ 后文"
    tokens = tokenize_for_bm25(text)
    assert "$$ Z_0 = \\sqrt{L/C} $$" in tokens


def test_tokenize_preserves_inline_formula_as_atom():
    text = "已知 $\\beta = \\omega \\sqrt{LC}$ 求解"
    tokens = tokenize_for_bm25(text)
    assert "$\\beta = \\omega \\sqrt{LC}$" in tokens


def test_index_search_returns_chunk_ids_ordered():
    chunks = [
        {"id": "c1", "content": "传输线特性阻抗的定义"},
        {"id": "c2", "content": "驻波比与反射系数的关系"},
        {"id": "c3", "content": "微波频段的定义与范围"},
    ]
    idx = BM25Index(chunks=chunks)
    results = idx.search("特性阻抗", top_k=2)
    assert len(results) == 2
    assert results[0][0] == "c1"
    assert results[0][1] > results[1][1]


def test_index_save_and_load_roundtrip(tmp_path: Path):
    chunks = [{"id": "c1", "content": "传输线"}, {"id": "c2", "content": "驻波"}]
    idx = BM25Index(chunks=chunks)
    p = tmp_path / "bm25.pkl"
    idx.save(p)
    assert p.exists()

    loaded = BM25Index.load(p)
    assert loaded.chunk_ids == idx.chunk_ids
    out_orig = idx.search("传输线", top_k=2)
    out_loaded = loaded.search("传输线", top_k=2)
    assert [r[0] for r in out_orig] == [r[0] for r in out_loaded]


def test_empty_chunks_raises():
    with pytest.raises(ValueError):
        BM25Index(chunks=[])
```

- [ ] **Step 4: Run to verify failure**

Run: `pytest tests/test_bm25_index.py -v`
Expected: ImportError.

- [ ] **Step 5: Write `src/microwave_rag/indexing/bm25_index.py`**

```python
from __future__ import annotations
import pickle
from pathlib import Path

import jieba
import regex as re
from rank_bm25 import BM25Okapi


_FORMULA_RE = re.compile(r"\$\$.+?\$\$|\$[^$\n]+\$", re.DOTALL)


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize Chinese text with formulas preserved as single tokens.

    Formula spans (`$$..$$` and `$..$`) are extracted whole; surrounding
    text is jieba-tokenized.
    """
    parts: list[str] = []
    cursor = 0
    for m in _FORMULA_RE.finditer(text):
        if m.start() > cursor:
            parts.extend(jieba.cut(text[cursor:m.start()]))
        parts.append(m.group(0))
        cursor = m.end()
    if cursor < len(text):
        parts.extend(jieba.cut(text[cursor:]))
    return [t for t in parts if t.strip()]


class BM25Index:
    def __init__(
        self,
        chunks: list[dict] | None = None,
        *,
        model: BM25Okapi | None = None,
        chunk_ids: list[str] | None = None,
    ) -> None:
        if model is not None and chunk_ids is not None:
            self.model = model
            self.chunk_ids = chunk_ids
            return
        if not chunks:
            raise ValueError("BM25Index requires non-empty chunks list")
        tokens = [tokenize_for_bm25(c["content"]) for c in chunks]
        self.model = BM25Okapi(tokens)
        self.chunk_ids = [c["id"] for c in chunks]

    def search(self, query: str, top_k: int = 30) -> list[tuple[str, float]]:
        q_tokens = tokenize_for_bm25(query)
        scores = self.model.get_scores(q_tokens)
        ranked = sorted(
            zip(self.chunk_ids, scores), key=lambda x: x[1], reverse=True
        )
        return ranked[:top_k]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "chunk_ids": self.chunk_ids}, f)

    @classmethod
    def load(cls, path: str | Path) -> "BM25Index":
        with open(path, "rb") as f:
            data = pickle.load(f)
        return cls(model=data["model"], chunk_ids=data["chunk_ids"])
```

- [ ] **Step 6: Update `src/microwave_rag/indexing/__init__.py`**

```python
from microwave_rag.indexing.embedder_client import EmbedderClient
from microwave_rag.indexing.qdrant_store import QdrantStore, chunk_id_to_uuid
from microwave_rag.indexing.bm25_index import BM25Index, tokenize_for_bm25

__all__ = [
    "EmbedderClient",
    "QdrantStore",
    "chunk_id_to_uuid",
    "BM25Index",
    "tokenize_for_bm25",
]
```

- [ ] **Step 7: Run tests**

Run: `pytest tests/test_bm25_index.py -v`
Expected: 6 PASS.

- [ ] **Step 8: Commit**

```bash
git add src/microwave_rag/indexing/ tests/test_bm25_index.py configs/default.yaml src/microwave_rag/utils/config.py
git commit -m "feat(indexing): BM25Index with formula-aware jieba tokenization"
```

---

## Task 5: LightRAG Chinese physics customization

**Important — LightRAG 1.4.16 architecture**: LightRAG does NOT take a custom entity-extraction prompt. It has built-in `entity_extraction_system_prompt` and `entity_extraction_user_prompt` with placeholders `{entity_types}`, `{language}`, `{examples}`, `{tuple_delimiter}`, `{completion_delimiter}`, `{input_text}`. Customization happens via:

1. `addon_params={"entity_types": [...], "language": "Chinese"}` — fills placeholders
2. `lightrag.prompt.PROMPTS["entity_extraction_examples"] = [...]` — replaces the few-shot examples (a `list[str]`)

Entities AND relations are extracted **in the same call**, not separate prompts. Output schema:
- Entity row: `entity<|#|>NAME<|#|>TYPE<|#|>DESCRIPTION`
- Relation row: `relation<|#|>SRC<|#|>TGT<|#|>KEYWORDS<|#|>DESCRIPTION`
- Closing line: `<|COMPLETE|>`

This task ships a Python module (not text files) holding our Chinese physics types and few-shot examples.

**Files:**
- Create: `src/microwave_rag/indexing/lightrag_zh_config.py`
- Create: `tests/test_lightrag_zh_config.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_lightrag_zh_config.py
from microwave_rag.indexing.lightrag_zh_config import (
    ENTITY_TYPES_ZH,
    LANGUAGE,
    EXAMPLES_ZH,
)


def test_entity_types_are_chinese_physics_categories():
    expected = {"物理量", "电路元件", "公式编号", "数学符号", "物理现象", "方法", "单位"}
    assert expected.issubset(set(ENTITY_TYPES_ZH))


def test_language_is_chinese():
    assert LANGUAGE in {"Chinese", "中文"}


def test_examples_is_nonempty_list_of_strings():
    assert isinstance(EXAMPLES_ZH, list)
    assert len(EXAMPLES_ZH) >= 1
    assert all(isinstance(e, str) for e in EXAMPLES_ZH)


def test_examples_use_lightrag_delimiters():
    """Each example must contain the entity row + relation row + completion
    delimiter syntax that lightrag's parser expects."""
    for ex in EXAMPLES_ZH:
        assert "<|#|>" in ex or "{tuple_delimiter}" in ex
        assert "<|COMPLETE|>" in ex or "{completion_delimiter}" in ex
        assert "entity" in ex
        assert "relation" in ex


def test_examples_contain_chinese_physics_content():
    """At least one example must cite a real physics concept."""
    joined = "\n".join(EXAMPLES_ZH)
    assert any(term in joined for term in ["传输线", "特性阻抗", "驻波", "电磁", "波导", "谐振"])
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_lightrag_zh_config.py -v`
Expected: ImportError on `lightrag_zh_config`.

- [ ] **Step 3: Write `src/microwave_rag/indexing/lightrag_zh_config.py`**

```python
"""Chinese-physics customization for LightRAG entity/relation extraction.

LightRAG 1.4.16 fills its entity-extraction prompt from `addon_params`
and `lightrag.prompt.PROMPTS["entity_extraction_examples"]`. We provide
those values here so the extraction targets physics concepts instead of
the default novel-domain entities (Person/Organization/etc.).

Output rows that the LLM must produce per chunk:
  entity<|#|>NAME<|#|>TYPE<|#|>DESCRIPTION
  relation<|#|>SRC<|#|>TGT<|#|>KEYWORDS<|#|>DESCRIPTION
followed by a final <|COMPLETE|> marker.
"""
from __future__ import annotations


LANGUAGE = "Chinese"


ENTITY_TYPES_ZH: list[str] = [
    "物理量",       # 电压、阻抗、波长、频率、相位常数 等
    "电路元件",     # 电感、电容、传输线、波导、谐振腔 等
    "公式编号",     # (3.2.5)、(3-1) 等
    "数学符号",     # β、ω、Z₀、Γ、∇² 等
    "物理现象",     # 反射、谐振、驻波、群聚、空间电荷波 等
    "方法",         # 分离变量法、史密斯圆图、阻抗匹配、扰动法 等
    "单位",         # 欧姆、法拉、赫兹、伏特 等
]


# Few-shot examples in LightRAG's strict format. Use literal '{tuple_delimiter}'
# / '{completion_delimiter}' placeholders — LightRAG substitutes them at
# extraction time. The Entity_types preamble must enumerate the Chinese types.
_EX1 = """<Entity_types>
["物理量","电路元件","公式编号","数学符号","物理现象","方法","单位"]

<Input Text>
```
传输线的特性阻抗 $Z_0 = \\sqrt{L/C}$ 仅取决于传输线的几何结构与介质参数，与频率无关。式 (3.2.1) 给出了在无耗情况下的简化形式。当负载阻抗 $Z_L$ 与 $Z_0$ 相等时，反射系数 $\\Gamma$ 为零，传输线处于阻抗匹配状态。
```

<Output>
entity{tuple_delimiter}特性阻抗{tuple_delimiter}物理量{tuple_delimiter}传输线上电压与电流的比值，仅由传输线结构与介质决定，记作 Z_0。
entity{tuple_delimiter}传输线{tuple_delimiter}电路元件{tuple_delimiter}用于传输高频信号的导波结构，其特性阻抗由几何与介质决定。
entity{tuple_delimiter}负载阻抗{tuple_delimiter}物理量{tuple_delimiter}接在传输线末端的负载呈现的阻抗，记作 Z_L。
entity{tuple_delimiter}反射系数{tuple_delimiter}物理量{tuple_delimiter}入射波与反射波的复振幅之比，记作 Γ。
entity{tuple_delimiter}阻抗匹配{tuple_delimiter}方法{tuple_delimiter}通过使负载阻抗与特性阻抗相等以消除反射的技术。
entity{tuple_delimiter}(3.2.1){tuple_delimiter}公式编号{tuple_delimiter}给出无耗传输线特性阻抗简化形式的公式。
entity{tuple_delimiter}Z_0{tuple_delimiter}数学符号{tuple_delimiter}特性阻抗的常用记号。
entity{tuple_delimiter}Γ{tuple_delimiter}数学符号{tuple_delimiter}反射系数的常用记号。
relation{tuple_delimiter}特性阻抗{tuple_delimiter}传输线{tuple_delimiter}描述, 物理量归属{tuple_delimiter}特性阻抗是传输线的固有物理量。
relation{tuple_delimiter}阻抗匹配{tuple_delimiter}反射系数{tuple_delimiter}使...为零, 条件{tuple_delimiter}阻抗匹配条件下反射系数为零。
relation{tuple_delimiter}负载阻抗{tuple_delimiter}特性阻抗{tuple_delimiter}相等条件{tuple_delimiter}负载阻抗等于特性阻抗时实现阻抗匹配。
relation{tuple_delimiter}(3.2.1){tuple_delimiter}特性阻抗{tuple_delimiter}定义{tuple_delimiter}式 (3.2.1) 定义了无耗情况下的特性阻抗。
{completion_delimiter}

"""

_EX2 = """<Entity_types>
["物理量","电路元件","公式编号","数学符号","物理现象","方法","单位"]

<Input Text>
```
对于无耗传输线，相位常数 $\\beta = \\omega \\sqrt{LC}$，群速度 $v_g = d\\omega / d\\beta$。当工作频率远低于截止频率时，色散可以忽略，群速度近似等于相速度。式 (4-7) 给出了波导的截止频率。
```

<Output>
entity{tuple_delimiter}相位常数{tuple_delimiter}物理量{tuple_delimiter}电磁波在传输线上每单位长度产生的相位变化，记作 β。
entity{tuple_delimiter}群速度{tuple_delimiter}物理量{tuple_delimiter}波包能量传播的速度，定义为角频率对相位常数的导数。
entity{tuple_delimiter}相速度{tuple_delimiter}物理量{tuple_delimiter}电磁波等相位面的传播速度。
entity{tuple_delimiter}截止频率{tuple_delimiter}物理量{tuple_delimiter}波导能传播某模式的最低频率。
entity{tuple_delimiter}色散{tuple_delimiter}物理现象{tuple_delimiter}不同频率分量传播速度不同导致波形畸变的现象。
entity{tuple_delimiter}波导{tuple_delimiter}电路元件{tuple_delimiter}用于约束并引导电磁波传播的金属管道结构。
entity{tuple_delimiter}β{tuple_delimiter}数学符号{tuple_delimiter}相位常数的常用记号。
entity{tuple_delimiter}(4-7){tuple_delimiter}公式编号{tuple_delimiter}给出波导截止频率的公式。
relation{tuple_delimiter}群速度{tuple_delimiter}相位常数{tuple_delimiter}定义关系{tuple_delimiter}群速度由角频率对相位常数的导数定义。
relation{tuple_delimiter}群速度{tuple_delimiter}相速度{tuple_delimiter}近似关系, 低频条件{tuple_delimiter}远低于截止频率时群速度近似等于相速度。
relation{tuple_delimiter}色散{tuple_delimiter}群速度{tuple_delimiter}导致差异{tuple_delimiter}色散使不同频率分量的群速度不同。
relation{tuple_delimiter}截止频率{tuple_delimiter}波导{tuple_delimiter}属性{tuple_delimiter}截止频率是波导对特定模式的固有属性。
relation{tuple_delimiter}(4-7){tuple_delimiter}截止频率{tuple_delimiter}定义{tuple_delimiter}式 (4-7) 给出截止频率的计算式。
{completion_delimiter}

"""


EXAMPLES_ZH: list[str] = [_EX1, _EX2]
```

- [ ] **Step 4: Update `src/microwave_rag/indexing/__init__.py`**

```python
from microwave_rag.indexing.embedder_client import EmbedderClient
from microwave_rag.indexing.qdrant_store import QdrantStore, chunk_id_to_uuid
from microwave_rag.indexing.bm25_index import BM25Index, tokenize_for_bm25
from microwave_rag.indexing.lightrag_zh_config import (
    ENTITY_TYPES_ZH,
    LANGUAGE,
    EXAMPLES_ZH,
)

__all__ = [
    "EmbedderClient",
    "QdrantStore",
    "chunk_id_to_uuid",
    "BM25Index",
    "tokenize_for_bm25",
    "ENTITY_TYPES_ZH",
    "LANGUAGE",
    "EXAMPLES_ZH",
]
```

- [ ] **Step 5: Run tests**

Run: `pytest tests/test_lightrag_zh_config.py -v`
Expected: 5 PASS.

- [ ] **Step 6: Commit**

```bash
git add src/microwave_rag/indexing/lightrag_zh_config.py src/microwave_rag/indexing/__init__.py tests/test_lightrag_zh_config.py
git commit -m "feat(indexing): Chinese-physics entity types and few-shot examples for LightRAG extraction"
```

---

## Task 6: LightRAGBuilder

Wires our `OllamaClient` (deepseek-r1:14b) and `EmbedderClient` (bge-m3) into LightRAG 1.4.16, injects Chinese physics types via `addon_params`, and overrides `entity_extraction_examples` with our few-shot demos from T5.

**Files:**
- Create: `src/microwave_rag/indexing/lightrag_builder.py`
- Modify: `src/microwave_rag/indexing/__init__.py`
- Create: `tests/test_lightrag_builder.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_lightrag_builder.py
from unittest.mock import patch, MagicMock
from pathlib import Path
from microwave_rag.indexing.lightrag_builder import LightRAGBuilder


def test_builder_overrides_prompts_examples(tmp_path: Path):
    """The builder must replace lightrag.prompt.PROMPTS['entity_extraction_examples']
    with the Chinese physics few-shot examples from lightrag_zh_config."""
    with patch("microwave_rag.indexing.lightrag_builder.LightRAG") as mock_rag_cls:
        mock_rag_cls.return_value = MagicMock()
        from lightrag.prompt import PROMPTS
        original_examples = PROMPTS.get("entity_extraction_examples")
        try:
            LightRAGBuilder(
                working_dir=str(tmp_path / "storage"),
                llm_client=MagicMock(),
                embedder=MagicMock(),
            )
            assert PROMPTS["entity_extraction_examples"] != original_examples
            joined = "\n".join(PROMPTS["entity_extraction_examples"])
            assert "传输线" in joined or "特性阻抗" in joined
        finally:
            if original_examples is not None:
                PROMPTS["entity_extraction_examples"] = original_examples


def test_builder_passes_chinese_addon_params(tmp_path: Path):
    """LightRAG must be constructed with addon_params containing our Chinese
    entity types and language='Chinese'."""
    with patch("microwave_rag.indexing.lightrag_builder.LightRAG") as mock_rag_cls:
        mock_rag_cls.return_value = MagicMock()
        LightRAGBuilder(
            working_dir=str(tmp_path / "storage"),
            llm_client=MagicMock(),
            embedder=MagicMock(),
        )
        kwargs = mock_rag_cls.call_args.kwargs
        addon = kwargs.get("addon_params", {})
        assert "entity_types" in addon
        assert "物理量" in addon["entity_types"]
        assert "电路元件" in addon["entity_types"]
        assert addon.get("language") in {"Chinese", "中文"}


def test_insert_chunks_calls_rag_insert_per_chunk(tmp_path: Path):
    chunks = [
        {"id": "c1", "content": "传输线特性阻抗", "section_path": ["第3章", "3.2"]},
        {"id": "c2", "content": "驻波比", "section_path": ["第3章", "3.3"]},
    ]
    with patch("microwave_rag.indexing.lightrag_builder.LightRAG") as mock_rag_cls:
        mock_rag = MagicMock()
        mock_rag.insert = MagicMock()
        mock_rag_cls.return_value = mock_rag

        builder = LightRAGBuilder(
            working_dir=str(tmp_path / "storage"),
            llm_client=MagicMock(),
            embedder=MagicMock(),
        )
        n = builder.insert_chunks(chunks)

    assert n == 2
    assert mock_rag.insert.call_count == 2
    # Section path is prepended to each insert
    inserted_texts = [call.args[0] for call in mock_rag.insert.call_args_list]
    assert any("第3章" in t for t in inserted_texts)


def test_embedding_func_wraps_embedder_client(tmp_path: Path):
    """The async embedding callback must call EmbedderClient.embed and return
    the dense vectors only."""
    embedder = MagicMock()
    embedder.embed.return_value = {"dense": [[0.1, 0.2], [0.3, 0.4]]}

    with patch("microwave_rag.indexing.lightrag_builder.LightRAG") as mock_rag_cls:
        mock_rag_cls.return_value = MagicMock()
        builder = LightRAGBuilder(
            working_dir=str(tmp_path / "storage"),
            llm_client=MagicMock(),
            embedder=embedder,
        )
        emb_func_arg = mock_rag_cls.call_args.kwargs["embedding_func"]
        # In LightRAG 1.4.16 this is an EmbeddingFunc dataclass with a `.func`
        # attribute; on older versions it's a plain async callable.
        callable_func = getattr(emb_func_arg, "func", emb_func_arg)

        import asyncio
        result = asyncio.run(callable_func(["text1", "text2"]))

    assert result == [[0.1, 0.2], [0.3, 0.4]]
    embedder.embed.assert_called_once()
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_lightrag_builder.py -v`
Expected: ImportError.

- [ ] **Step 3: Write `src/microwave_rag/indexing/lightrag_builder.py`**

```python
from __future__ import annotations
from pathlib import Path
from typing import Any

from lightrag import LightRAG
from lightrag.utils import EmbeddingFunc
from lightrag.prompt import PROMPTS

from microwave_rag.generation import OllamaClient
from microwave_rag.indexing.embedder_client import EmbedderClient
from microwave_rag.indexing.lightrag_zh_config import (
    ENTITY_TYPES_ZH,
    LANGUAGE,
    EXAMPLES_ZH,
)
from microwave_rag.utils.logger import get_logger

log = get_logger("lightrag_builder")


class LightRAGBuilder:
    """Wraps LightRAG with our Ollama LLM, bge-m3 embedder, and Chinese-physics
    customization (entity types + few-shot examples)."""

    def __init__(
        self,
        *,
        working_dir: str,
        llm_client: OllamaClient,
        embedder: EmbedderClient,
        embedding_dim: int = 1024,
        max_token_size: int = 8192,
    ) -> None:
        self.llm_client = llm_client
        self.embedder = embedder

        # Replace LightRAG's default English few-shot examples with our
        # Chinese physics ones. This is a global mutation of the lightrag
        # PROMPTS dict — acceptable because we control the LightRAG
        # instance lifecycle and don't run multiple builders concurrently
        # against different domains.
        PROMPTS["entity_extraction_examples"] = EXAMPLES_ZH

        Path(working_dir).mkdir(parents=True, exist_ok=True)

        async def _llm_func(
            prompt: str,
            system_prompt: str | None = None,
            history_messages: list[dict] | None = None,
            **kwargs: Any,
        ) -> str:
            # LightRAG passes the full system+user prompt; OllamaClient already
            # strips <think>...</think> via strip_reasoning=True (default).
            return self.llm_client.generate(
                system=system_prompt or "You are a knowledge graph specialist.",
                user=prompt,
                max_tokens=kwargs.get("max_tokens", 2048),
                temperature=kwargs.get("temperature", 0.0),
            )

        async def _embedding_func(texts: list[str]) -> list[list[float]]:
            out = self.embedder.embed(texts, return_dense=True, return_sparse=False)
            return out["dense"]

        embedding_func = EmbeddingFunc(
            embedding_dim=embedding_dim,
            max_token_size=max_token_size,
            func=_embedding_func,
        )

        self.rag = LightRAG(
            working_dir=str(working_dir),
            llm_model_func=_llm_func,
            embedding_func=embedding_func,
            addon_params={
                "entity_types": ENTITY_TYPES_ZH,
                "language": LANGUAGE,
            },
        )

    def insert_chunks(self, chunks: list[dict]) -> int:
        """Insert each chunk's content (with section path prefix) into LightRAG.
        Each insert triggers entity+relation extraction via the LLM, so this is
        slow (~10-30s/chunk on deepseek-r1:14b)."""
        n = 0
        for c in chunks:
            text = c["content"]
            section_path = " > ".join(c.get("section_path", []))
            if section_path:
                text = f"[{section_path}]\n{text}"
            self.rag.insert(text)
            n += 1
            if n % 5 == 0:
                log.info("inserted {}/{} chunks into lightrag", n, len(chunks))
        return n
```

- [ ] **Step 4: Update `src/microwave_rag/indexing/__init__.py`**

```python
from microwave_rag.indexing.embedder_client import EmbedderClient
from microwave_rag.indexing.qdrant_store import QdrantStore, chunk_id_to_uuid
from microwave_rag.indexing.bm25_index import BM25Index, tokenize_for_bm25
from microwave_rag.indexing.lightrag_zh_config import (
    ENTITY_TYPES_ZH,
    LANGUAGE,
    EXAMPLES_ZH,
)
from microwave_rag.indexing.lightrag_builder import LightRAGBuilder

__all__ = [
    "EmbedderClient",
    "QdrantStore",
    "chunk_id_to_uuid",
    "BM25Index",
    "tokenize_for_bm25",
    "ENTITY_TYPES_ZH",
    "LANGUAGE",
    "EXAMPLES_ZH",
    "LightRAGBuilder",
]
```

- [ ] **Step 5: Run tests**

Run: `pytest tests/test_lightrag_builder.py -v`
Expected: 4 PASS.

- [ ] **Step 6: Commit**

```bash
git add src/microwave_rag/indexing/lightrag_builder.py src/microwave_rag/indexing/__init__.py tests/test_lightrag_builder.py
git commit -m "feat(indexing): LightRAGBuilder wires deepseek-r1 + bge-m3 + Chinese addon_params"
```

---

## Task 7: Indexing CLI scripts

Three independent scripts that consume `data/processed/chunks.jsonl` and write to their respective indices.

**Files:**
- Create: `scripts/03_build_vector.py`
- Create: `scripts/04_build_bm25.py`
- Create: `scripts/05_build_lightrag.py`

- [ ] **Step 1: Write `scripts/03_build_vector.py`**

```python
"""Build the Qdrant dense+sparse vector index from chunks.jsonl."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from microwave_rag.utils import load_config, get_logger
from microwave_rag.indexing import EmbedderClient, QdrantStore

log = get_logger("build_vector")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True, help="path to chunks.jsonl")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--chunking", default="configs/chunking.yaml")
    ap.add_argument("--collection", default=None,
                    help="override config qdrant.collection")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    cfg = load_config(args.config, args.chunking)
    collection = args.collection or cfg.qdrant.collection

    chunks = [
        json.loads(line)
        for line in Path(args.chunks).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    log.info("loaded {} chunks", len(chunks))

    embedder = EmbedderClient(url=cfg.embedding.url)
    if not embedder.healthz():
        raise SystemExit(f"embedding service not reachable at {cfg.embedding.url}")

    store = QdrantStore(
        url=cfg.qdrant.url,
        collection=collection,
        dense_dim=cfg.embedding.dim,
    )
    store.ensure_collection()
    n = store.upsert_chunks(chunks, embedder=embedder, batch_size=args.batch_size)
    log.info("upserted {} points into collection={}", n, collection)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Write `scripts/04_build_bm25.py`**

```python
"""Build the BM25 index from chunks.jsonl."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from microwave_rag.utils import load_config, get_logger
from microwave_rag.indexing import BM25Index

log = get_logger("build_bm25")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True, help="path to chunks.jsonl")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--chunking", default="configs/chunking.yaml")
    ap.add_argument("--out", default=None,
                    help="override config indexing.bm25_path")
    args = ap.parse_args()

    cfg = load_config(args.config, args.chunking)
    out_path = args.out or cfg.indexing.bm25_path

    chunks = [
        json.loads(line)
        for line in Path(args.chunks).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    log.info("loaded {} chunks", len(chunks))

    idx = BM25Index(chunks=chunks)
    idx.save(out_path)
    log.info("wrote bm25 index to {} ({} chunks)", out_path, len(chunks))


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Write `scripts/05_build_lightrag.py`**

```python
"""Build the LightRAG knowledge graph from chunks.jsonl. Slow — runs LLM
extraction per chunk via deepseek-r1:14b."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from microwave_rag.utils import load_config, get_logger
from microwave_rag.generation import OllamaClient
from microwave_rag.indexing import EmbedderClient, LightRAGBuilder

log = get_logger("build_lightrag")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True, help="path to chunks.jsonl")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--chunking", default="configs/chunking.yaml")
    ap.add_argument("--working-dir", default=None,
                    help="override config indexing.lightrag_dir")
    ap.add_argument("--limit", type=int, default=None,
                    help="optional cap on chunks to insert (for quick testing)")
    args = ap.parse_args()

    cfg = load_config(args.config, args.chunking)
    working_dir = args.working_dir or cfg.indexing.lightrag_dir

    chunks = [
        json.loads(line)
        for line in Path(args.chunks).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit is not None:
        chunks = chunks[: args.limit]
    log.info("loaded {} chunks (limit={})", len(chunks), args.limit)

    llm = OllamaClient(host=cfg.llm.host, model_tag=cfg.llm.model_tag, timeout=600)
    embedder = EmbedderClient(url=cfg.embedding.url)
    if not embedder.healthz():
        raise SystemExit(f"embedding service not reachable at {cfg.embedding.url}")

    builder = LightRAGBuilder(
        working_dir=working_dir,
        llm_client=llm,
        embedder=embedder,
    )
    n = builder.insert_chunks(chunks)
    log.info("inserted {} chunks into lightrag at {}", n, working_dir)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Verify all 3 scripts have valid `--help`**

Run:
```
python scripts/03_build_vector.py --help
python scripts/04_build_bm25.py --help
python scripts/05_build_lightrag.py --help
```
Expected: each prints argparse help and exits 0.

- [ ] **Step 5: Commit**

```bash
git add scripts/03_build_vector.py scripts/04_build_bm25.py scripts/05_build_lightrag.py
git commit -m "feat(scripts): CLI entry points for vector / bm25 / lightrag index builds"
```

---

## Task 8: Full ingest orchestrator

Chains chunking + all three index builds into one script. Convenience for users; underlying scripts can still be run independently.

**Files:**
- Create: `scripts/99_full_ingest.py`

- [ ] **Step 1: Write `scripts/99_full_ingest.py`**

```python
"""End-to-end pipeline: raw mathpix md → chunks → 3 indices populated.

Runs scripts 02 (chunking via run_ingest), 03 (vector), 04 (bm25), 05 (lightrag)
in sequence. Each step writes its own artifacts; stop midway with Ctrl-C and
re-run the individual script to resume."""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path

from microwave_rag.utils import get_logger

log = get_logger("full_ingest")


def run(cmd: list[str]) -> None:
    log.info("$ {}", " ".join(cmd))
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        log.error("step failed with exit code {}", proc.returncode)
        sys.exit(proc.returncode)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="raw .md path")
    ap.add_argument("--out-dir", required=True,
                    help="output dir for chunks.jsonl/parents.jsonl/formula_index.json")
    ap.add_argument("--skip-lightrag", action="store_true",
                    help="skip the slow LightRAG step (useful for quick iterations)")
    ap.add_argument("--lightrag-limit", type=int, default=None,
                    help="cap chunks for lightrag (e.g. --lightrag-limit 20 for fast smoke)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    chunks_path = out_dir / "chunks.jsonl"

    log.info("=== Step 1/4: chunking ===")
    run([sys.executable, "scripts/run_ingest.py", "--input", args.input, "--out", str(out_dir)])

    log.info("=== Step 2/4: vector index ===")
    run([sys.executable, "scripts/03_build_vector.py", "--chunks", str(chunks_path)])

    log.info("=== Step 3/4: bm25 index ===")
    run([sys.executable, "scripts/04_build_bm25.py", "--chunks", str(chunks_path)])

    if args.skip_lightrag:
        log.info("=== Step 4/4: lightrag — SKIPPED ===")
    else:
        log.info("=== Step 4/4: lightrag (slow, ~10s/chunk) ===")
        cmd = [sys.executable, "scripts/05_build_lightrag.py", "--chunks", str(chunks_path)]
        if args.lightrag_limit is not None:
            cmd.extend(["--limit", str(args.lightrag_limit)])
        run(cmd)

    log.info("=== full ingest complete ===")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Verify `--help` works**

Run: `python scripts/99_full_ingest.py --help`
Expected: argparse help.

- [ ] **Step 3: Commit**

```bash
git add scripts/99_full_ingest.py
git commit -m "feat(scripts): 99_full_ingest orchestrator chaining chunking + 3 indices"
```

---

## Task 9: Real-data smoke (acceptance)

End-to-end smoke against real `data/raw/第三章.md`. Requires the three local services up (qdrant, embedding, ollama). LightRAG is run with `--limit 5` to keep total runtime under a few minutes.

**Files:**
- Create: `tests/test_full_ingest_smoke.py`

- [ ] **Step 1: Write the smoke test**

```python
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
```

- [ ] **Step 2: Run the smoke (services must be up)**

If Docker + Ollama are running:

Run: `pytest tests/test_full_ingest_smoke.py -m integration -v`
Expected: 1 PASS in ~30-60 seconds.

If services aren't up: skip is OK; `pytest -m "not integration"` should still be fully green.

- [ ] **Step 3: Run full unit suite (no regression)**

Run: `pytest -m "not integration" -v`
Expected: 89 + (4 from T2: minus 1 integration) + (5 from T3: minus 1 integration) + 6 (T4) + 2 (T6) = ~107 PASS.

(Exact count depends on integration-marked test placement; the key check is "no failures, no regressions".)

- [ ] **Step 4: Commit**

```bash
git add tests/test_full_ingest_smoke.py
git commit -m "test: acceptance smoke for full ingest pipeline against real chapter"
```

---

## Acceptance

After all 9 tasks:

- ✅ `pytest -m "not integration" -v` — all green, ~107 tests pass
- ✅ Non-leaf section intro content is now chunked (T1 fix)
- ✅ `python scripts/99_full_ingest.py --input data/raw/第三章.md --out-dir data/processed/demo_full --skip-lightrag` runs to completion when qdrant + embedding services are up
- ✅ `data/processed/demo_full/` contains `chunks.jsonl`, `parents.jsonl`, `formula_index.json`, plus the indices in `data/processed/bm25_index.pkl` and Qdrant collection `microwave_rag`
- ✅ `pytest tests/test_full_ingest_smoke.py -m integration -v` passes when services are up

## Out of scope (for Plan B, retrieval+generation)

- Hybrid retrieval (RRF fusion of dense / sparse / lightrag)
- Reranker integration in retrieval flow
- Context builder (parent fill + formula reverse-index lookup + section ordering)
- Generation prompt + Ollama-driven Q&A
- FastAPI `/query` endpoint
- Citation / trace structure for answers
