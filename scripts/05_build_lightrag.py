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
    ap.add_argument("--model", default="qwen3:14b",
                    help="ollama model tag for entity extraction. qwen3:14b is "
                         "much better at strict-format following than r1; r1 "
                         "produces malformed/hallucinated tuples.")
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
    log.info("using LLM model: {}", args.model)

    llm = OllamaClient(host=cfg.llm.host, model_tag=args.model, timeout=600)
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
