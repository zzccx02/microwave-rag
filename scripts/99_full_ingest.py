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
