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
