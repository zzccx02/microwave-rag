from __future__ import annotations
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from microwave_rag.preprocessing import prepare_md, parse_structure
from microwave_rag.chunking import (
    build_chunks,
    enrich_with_context,
    build_formula_index,
)
from microwave_rag.utils.logger import get_logger
from microwave_rag.utils.tokenizer import TokenizerLike

log = get_logger("ingest")


def run_ingest(
    *,
    raw_md_path: Path,
    out_dir: Path,
    tokenizer: TokenizerLike,
    llm: Any,
    chunking_kwargs: dict[str, Any],
    prompt_template: str,
    glue_phrases: list[str] | None = None,
) -> dict[str, Any]:
    raw = Path(raw_md_path).read_text(encoding="utf-8")
    log.info("read {} bytes from {}", len(raw), raw_md_path)

    normalized = prepare_md(raw)
    sections = parse_structure(normalized)
    log.info("parsed {} top-level section(s)", len(sections))

    parents, children = build_chunks(
        md=normalized,
        sections=sections,
        tokenizer=tokenizer,
        glue_phrases=glue_phrases or [],
        **chunking_kwargs,
    )
    log.info("built {} parent / {} child chunks", len(parents), len(children))

    children = enrich_with_context(
        children, llm=llm, prompt_template=prompt_template,
    )
    log.info("contextual enrichment done")

    formula_index = build_formula_index(children)
    log.info("formula index has {} entries", len(formula_index))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "parents.jsonl", "w", encoding="utf-8") as f:
        for p in parents:
            f.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")
    with open(out_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in children:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    with open(out_dir / "formula_index.json", "w", encoding="utf-8") as f:
        json.dump(formula_index, f, ensure_ascii=False, indent=2)

    return {
        "n_parents": len(parents),
        "n_chunks": len(children),
        "n_formulas": len(formula_index),
        "out_dir": str(out_dir),
    }
