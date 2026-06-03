# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```powershell
# Install project in editable mode
pip install -e ".[dev]"

# Run all unit tests (excludes integration tests requiring services)
pytest -m "not integration"

# Run a single test file
pytest tests/test_splitter.py -v

# Run a specific test
pytest tests/test_splitter.py::test_formula_atom_not_broken -v

# Run integration tests (requires Qdrant + embedding + reranker + Ollama running)
pytest -m integration

# Run chunking regression tests (formula + derivation chain unbreakable samples)
pytest tests/test_chunking_atoms.py -v

# Lint
ruff check src/ tests/

# Type check
mypy src/

# Run the full ingest pipeline on a chapter
python scripts/run_ingest.py --input data/raw/第三章.md --out data/processed/demo

# Start all services (one command)
.\scripts\start_all.ps1

# Stop all services
.\scripts\stop_all.ps1

# Start individual services
.\scripts\start_embedding.ps1    # bge-m3 embedding on :8001
.\scripts\start_reranker.ps1     # reranker on :8002
.\scripts\start_api.ps1          # FastAPI /query on :8080
.\scripts\start_ui.ps1           # Streamlit on :8501

# Run ingest + build indexes
python scripts/run_ingest.py --input data/raw/第三章.md --out data/processed/demo
python scripts/03_build_vector.py
python scripts/04_build_bm25.py
python scripts/05_build_lightrag.py
python scripts/99_full_ingest.py  # end-to-end

# Default Ollama model
ollama run deepseek-r1:14b
```

## Project Overview

Local RAG Q&A system over a single Chinese microwave electronics textbook (~700 pages, mathpix-converted to markdown). Dense formulas, cross-chapter references, and OCR noise are the main challenges.

### Pipeline Architecture

```
raw.md -> preprocessing (clean + normalize + structure tree)
       -> formula-aware chunking (parent/child split)
       -> contextual enrichment (LLM summary per chunk)
       -> 3-way indexing: Qdrant (dense+sparse), BM25 (jieba), LightRAG graph
       -> hybrid retrieval (dense + sparse + graph -> RRF -> bge-reranker)
       -> context builder (parent backfill + formula ref backfill)
       -> LLM generation (DeepSeek-R1-14B / Qwen3-14B via Ollama)
       -> citation extraction -> answer
```

### Key Design Decisions

- **Embedding (bge-m3) and reranker (bge-reranker-v2-m3) run on CPU** to reserve GPU VRAM for the LLM (5060 Ti 16GB can't fit all three + Windows overhead)
- **Ollama runs LLM** on GPU (local or remote via SSH tunnel to AutoDL RTX 4090)
- **Qdrant** in Docker for dense+sparse hybrid search
- **Parent/child chunk strategy**: parent = deepest section leaf (for generation context), child = token-bounded semantic segments (for retrieval). Formula atoms ($$...$$, \begin{equation}...) are indivisible.
- **Formula-aware chunking**: derivation glue phrases ("代入", "由此可得", "因此", etc.) prevent breaking inference chains
- **Three retrieval paths** fused via RRF (weights: dense 1.0, sparse 0.8, graph 0.6), reranked to top 8
- **DeepSeek-R1-14B** (Qwen-14B distilled, Q4_K_M) is the primary LLM for all roles (generation, extraction, contextual enrichment). Qwen3-14B available as alternative.

### Source Layout

```
src/microwave_rag/
  preprocessing/    md_cleaner, delimiter/formula normalizer, structure_parser, heading_leveler, orphan_id_binder
  chunking/         segments (text/formula/table atoms), splitter (2-pass algo), enricher, formula_indexer, schema
  indexing/         embedder_client, qdrant_store, bm25_index, lightrag_builder (+ zh config)
  retrieval/        dense, sparse, graph, hybrid (RRF fusion), reranker_client
  generation/       ollama_client, context_builder (parent+formula backfill), answer_generator, citation
  pipeline/         ingest (orchestrates preprocessing->chunking->enrichment->index), query (end-to-end query)
  utils/            config (pydantic-settings + yaml), logger (loguru), tokenizer

app/                  FastAPI (api.py) + Streamlit UI (ui_streamlit.py)
scripts/              Ingest/vector/BM25/LightRAG build scripts, start_*.ps1, chat_cli
configs/              default.yaml (model/retrieval/indexing params), chunking.yaml, prompts/
tests/                One test file per module, conftest with session-level fixtures
services/             Standalone FastAPI embedding server + reranker server
data/raw/             Mathpix markdown output (not in git)
data/processed/       Chunks, vector indexes, BM25 pickle, formula index (not in git)
```

### GPU/Deployment Modes

| Mode | Setup | When |
|---|---|---|
| Local GPU | Ollama on localhost:11434 | Testing, quick demos |
| LAN remote | $env:SSH_HOST="gpu", SSH tunnel | Own GPU server on LAN |
| AutoDL (recommended) | $env:SSH_HOST="autodl", SSH tunnel | VRAM tight, formal demo |

### Testing Patterns

- Tests use project_root and app_config session fixtures from conftest.py
- Integration tests marked with @pytest.mark.integration (require live services)
- Chunking regression tests in test_chunking_atoms.py use unbreakable_samples.json as golden fixtures
- Test files mirror module structure (one test file per source module)
- Tests can build the FastAPI app directly via build_app() with mock pipeline (no PROCESSED_DIR required)

### Current State

- 172 unit tests passing (pytest -m "not integration")
- Demo data: Chapter 3 only (~115 chunks), contextual summaries are stubs (StubLLM)
- LightRAG graph not yet built for demo
- Three documented innovation paths: A) validate evaluation framework, B) KG-enhanced retrieval, C) domain adaptation
