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
    # Optional ollama tag override. If None, the server-side default is used.
    # Must be one of the tags listed in /models.
    model: str | None = None
    # Optional Qwen3 thinking-mode soft-switch. None means model default;
    # True forces /think; False forces /no_think for fast direct answers.
    # Ignored by models without `supports_thinking`.
    enable_thinking: bool | None = None


class Citation(BaseModel):
    chunk_id: str
    section_path: list[str]
    snippet: str
    content: str = ""


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
    trace: dict[str, Any]


class ModelOption(BaseModel):
    tag: str
    label: str
    reasoning: bool = False
    supports_thinking: bool = False
    is_default: bool = False


class ModelsResponse(BaseModel):
    default: str
    models: list[ModelOption]


def build_app(
    *,
    pipeline: QueryPipeline,
    available_models: list[dict] | None = None,
    default_model: str | None = None,
) -> FastAPI:
    app = FastAPI(title="microwave-rag API")
    _models = available_models or []
    _default = default_model or (_models[0]["tag"] if _models else "")

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/models", response_model=ModelsResponse)
    def models() -> ModelsResponse:
        items = [
            ModelOption(
                tag=m["tag"],
                label=m["label"],
                reasoning=bool(m.get("reasoning", False)),
                supports_thinking=bool(m.get("supports_thinking", False)),
                is_default=(m["tag"] == _default),
            )
            for m in _models
        ]
        return ModelsResponse(default=_default, models=items)

    @app.post("/query", response_model=QueryResponse)
    def query(req: QueryRequest) -> QueryResponse:
        out = pipeline.query(
            req.query,
            model_tag=req.model,
            enable_thinking=req.enable_thinking,
        )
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
    available = [m.model_dump() for m in cfg.llm.available_models]
    return build_app(
        pipeline=pipeline,
        available_models=available,
        default_model=cfg.llm.model_tag,
    )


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
