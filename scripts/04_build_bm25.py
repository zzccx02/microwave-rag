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
