from pathlib import Path
import pytest
from microwave_rag.preprocessing.formula_normalizer import (
    normalize_formulas,
    extract_formula_id_from_block,
)


@pytest.fixture
def clean_md(fixtures_dir: Path) -> str:
    return (fixtures_dir / "tiny_chapter_clean.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("block,expected", [
    (r"$$ x = 1 \quad (3-1) $$", "3-1"),
    (r"$$ y = 2 \tag{3-2} $$", "3-2"),
    (r"$$ z = 3 \eqno{(3-3)} $$", "3-3"),
    (r"$$ w = 4 （3-4） $$", "3-4"),  # CJK parens
    (r"$$ no number $$", None),
])
def test_extract_formula_id(block, expected):
    assert extract_formula_id_from_block(block) == expected


def test_normalize_injects_html_comment(clean_md: str):
    out = normalize_formulas(clean_md)
    assert "<!--formula-id:3-1-->" in out
    assert "<!--formula-id:3-2-->" in out
    assert "<!--formula-id:3-3-->" in out


def test_normalize_preserves_body_references(clean_md: str):
    out = normalize_formulas(clean_md)
    assert "由式(3-1)与(3-2)联立" in out
    assert "代入式(3-3)" in out


def test_normalize_idempotent(clean_md: str):
    out1 = normalize_formulas(clean_md)
    out2 = normalize_formulas(out1)
    assert out1 == out2
