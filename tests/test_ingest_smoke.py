import json
from pathlib import Path
import pytest

from microwave_rag.pipeline.ingest import run_ingest


class FakeTok:
    def encode(self, s, add_special_tokens=False):
        return list(range(len(s)))


class StubLLM:
    def generate(self, system, user, max_tokens, temperature):
        return "stub-summary"


def test_ingest_writes_three_artifacts(tmp_path: Path, fixtures_dir: Path):
    raw = fixtures_dir / "tiny_chapter_raw.md"
    out = run_ingest(
        raw_md_path=raw,
        out_dir=tmp_path,
        tokenizer=FakeTok(),
        llm=StubLLM(),
        chunking_kwargs=dict(target_tokens=80, max_tokens=200, min_tokens=10),
        prompt_template="路径{section_path}\n正文{content}",
    )
    assert (tmp_path / "parents.jsonl").exists()
    assert (tmp_path / "chunks.jsonl").exists()
    assert (tmp_path / "formula_index.json").exists()

    # Each chunks.jsonl line is valid json with required keys
    with open(tmp_path / "chunks.jsonl", "r", encoding="utf-8") as f:
        lines = [json.loads(l) for l in f if l.strip()]
    assert lines
    for c in lines:
        for k in ("id", "parent_id", "section_path", "content",
                  "context_summary", "formulas_contained",
                  "formulas_referenced", "token_count"):
            assert k in c

    # Counts in 'out' summary match files
    assert out["n_chunks"] == len(lines)
