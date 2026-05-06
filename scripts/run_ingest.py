from __future__ import annotations
import argparse
from pathlib import Path

from microwave_rag.utils import load_config, get_logger
from microwave_rag.utils.tokenizer import get_tokenizer
from microwave_rag.generation import OllamaClient
from microwave_rag.pipeline import run_ingest

log = get_logger("cli")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="raw .md path")
    ap.add_argument("--out", required=True, help="output dir")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--chunking", default="configs/chunking.yaml")
    ap.add_argument("--prompt", default="configs/prompts/chunk_context.txt")
    args = ap.parse_args()

    cfg = load_config(args.config, args.chunking)
    tk = get_tokenizer(cfg.tokenizer.hf_repo, cfg.tokenizer.cache_dir)
    llm = OllamaClient(host=cfg.llm.host, model_tag=cfg.llm.model_tag)

    prompt_template = Path(args.prompt).read_text(encoding="utf-8")

    summary = run_ingest(
        raw_md_path=Path(args.input),
        out_dir=Path(args.out),
        tokenizer=tk,
        llm=llm,
        chunking_kwargs=dict(
            target_tokens=cfg.chunking.target_tokens,
            max_tokens=cfg.chunking.max_tokens,
            min_tokens=cfg.chunking.min_tokens,
            overlap_sentences=cfg.chunking.overlap_sentences,
        ),
        prompt_template=prompt_template,
        glue_phrases=cfg.chunking.glue_phrases,
    )
    log.info("ingest summary: {}", summary)


if __name__ == "__main__":
    main()
