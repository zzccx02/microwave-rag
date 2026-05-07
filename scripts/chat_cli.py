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
