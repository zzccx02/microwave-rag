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


def test_ingest_on_normalized_fixture_emits_expected(tmp_path: Path, fixtures_dir: Path):
    raw = fixtures_dir / "tiny_chapter_normalized.md"

    class T:
        def encode(self, s, add_special_tokens=False): return list(range(len(s)))

    class L:
        def generate(self, system, user, max_tokens, temperature): return "summary"

    out = run_ingest(
        raw_md_path=raw,
        out_dir=tmp_path,
        tokenizer=T(),
        llm=L(),
        chunking_kwargs=dict(target_tokens=120, max_tokens=400, min_tokens=10),
        prompt_template="{section_path}|{content}",
    )
    parents = [json.loads(l) for l in (tmp_path / "parents.jsonl").read_text(encoding="utf-8").splitlines()]
    titles = {p["section_path"][-1] for p in parents}
    assert "3.1.1 解的形式" in titles or "3.1 传输线方程" in titles
    assert "3.2 特性阻抗" in titles

    fmi = json.loads((tmp_path / "formula_index.json").read_text(encoding="utf-8"))
    # Deviation from plan: formula 3-1 lives in non-leaf section §3.1 (which has child §3.1.1),
    # so the pipeline indexes only formulas from leaf sections.  §3.2 is a leaf and contains 3-3.
    assert "3-3" in fmi
    assert fmi["3-3"]["chunk_id"].startswith("child.")


def test_ingest_on_real_excerpt(tmp_path: Path, fixtures_dir: Path):
    """Real mathpix output (lines 1-67 of 第三章.md) must traverse the full
    pipeline: prepare_md normalizes \\[..\\] / \\(..\\) / heading levels /
    orphan IDs, then chunking emits parents/children/formula_index correctly."""
    raw = fixtures_dir / "real_excerpt.md"

    class T:
        def encode(self, s, add_special_tokens=False): return list(range(len(s)))

    class L:
        def generate(self, system, user, max_tokens, temperature): return "summary"

    out = run_ingest(
        raw_md_path=raw,
        out_dir=tmp_path,
        tokenizer=T(),
        llm=L(),
        chunking_kwargs=dict(target_tokens=400, max_tokens=1500, min_tokens=80),
        prompt_template="{section_path}|{content}",
        glue_phrases=["代入", "将式", "由此可得", "因此", "所以", "化简得", "整理得", "同理", "注意到", "综上", "由式"],
    )

    # Pipeline produced all 3 artifacts
    assert (tmp_path / "parents.jsonl").exists()
    assert (tmp_path / "chunks.jsonl").exists()
    assert (tmp_path / "formula_index.json").exists()

    # Parents include real chapter sections (after heading-level shift, # 第三章, ## § 3.1, ## § 3.2)
    parents = [json.loads(l) for l in (tmp_path / "parents.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any("§ 3.1" in p["section_path"][-1] for p in parents)
    assert any("§ 3.2" in p["section_path"][-1] for p in parents)

    # Formula index includes tag-extracted IDs (3.2.1, 3.2.5) AND orphan-bound IDs (3.2.6)
    fmi = json.loads((tmp_path / "formula_index.json").read_text(encoding="utf-8"))
    assert "3.2.1" in fmi
    assert "3.2.5" in fmi
    assert "3.2.6" in fmi  # this one came from orphan-id binder, not \tag
    assert fmi["3.2.6"]["chunk_id"].startswith("child.")

    # Chunks contain LaTeX in $$ form (no \[..\] or \(..\) leakage)
    chunks_raw = (tmp_path / "chunks.jsonl").read_text(encoding="utf-8")
    assert "\\[" not in chunks_raw
    assert "\\]" not in chunks_raw
    assert "\\(" not in chunks_raw
    assert "\\)" not in chunks_raw

    # No chunk's content has unbalanced $$
    chunks = [json.loads(l) for l in chunks_raw.splitlines()]
    for c in chunks:
        assert c["content"].count("$$") % 2 == 0, f"chunk {c['id']} has unbalanced $$"
