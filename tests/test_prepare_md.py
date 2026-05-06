from pathlib import Path
from microwave_rag.preprocessing import prepare_md


def test_real_excerpt_full_pipeline(fixtures_dir: Path):
    raw = (fixtures_dir / "real_excerpt.md").read_text(encoding="utf-8")
    out = prepare_md(raw)

    # 1. all \[..\] converted
    assert "\\[" not in out and "\\]" not in out
    # 2. all \(..\) converted
    assert "\\(" not in out and "\\)" not in out
    # 3. balanced $$
    assert out.count("$$") % 2 == 0
    # 4. heading shifted: 第三章 must now be at level 1
    assert "\n# 第三章" in out or out.startswith("# 第三章")
    # 5. § 3.1 / § 3.2 sections must be at level 2
    assert "## § 3.1" in out or "\n## § 3.1" in out
    assert "## § 3.2" in out or "\n## § 3.2" in out
    # 6. tagged formulas got their comments
    assert "<!--formula-id:3.2.1-->" in out
    assert "<!--formula-id:3.2.5-->" in out
    # 7. the orphan (3.2.6) got bound
    assert "<!--formula-id:3.2.6-->" in out


def test_prepare_md_idempotent(fixtures_dir: Path):
    raw = (fixtures_dir / "real_excerpt.md").read_text(encoding="utf-8")
    once = prepare_md(raw)
    twice = prepare_md(once)
    assert once == twice
