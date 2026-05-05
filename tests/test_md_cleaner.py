from pathlib import Path
import pytest
from microwave_rag.preprocessing.md_cleaner import clean_md


@pytest.fixture
def raw_md(fixtures_dir: Path) -> str:
    return (fixtures_dir / "tiny_chapter_raw.md").read_text(encoding="utf-8")


def test_unclosed_inline_dollar_is_closed(raw_md: str):
    cleaned = clean_md(raw_md)
    # inline formula must be balanced: each line's $ count is even
    for line in cleaned.splitlines():
        assert line.count("$") % 2 == 0, f"unbalanced inline $: {line!r}"


def test_display_block_balanced(raw_md: str):
    cleaned = clean_md(raw_md)
    assert cleaned.count("$$") % 2 == 0


def test_escaped_dollar_left_alone(raw_md: str):
    cleaned = clean_md(raw_md)
    assert r"\$L\$" in cleaned


def test_collapse_double_spaces_in_inline_formula(raw_md: str):
    cleaned = clean_md(raw_md)
    assert "$Z_0 = \\sqrt{L/C}$" in cleaned or "$Z_0  =" not in cleaned


def test_does_not_strip_chapter_headers(raw_md: str):
    cleaned = clean_md(raw_md)
    assert "# 第3章 传输线" in cleaned
    assert "## 3.1 传输线方程" in cleaned
