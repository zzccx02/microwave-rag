from pathlib import Path
import pytest
from microwave_rag.preprocessing.structure_parser import parse_structure, SectionNode


@pytest.fixture
def normalized_md(fixtures_dir: Path) -> str:
    return (fixtures_dir / "tiny_chapter_normalized.md").read_text(encoding="utf-8")


def test_root_has_one_chapter(normalized_md: str):
    tree = parse_structure(normalized_md)
    assert len(tree) == 1
    assert tree[0].title == "第3章 传输线"
    assert tree[0].level == 1


def test_chapter_has_two_sections(normalized_md: str):
    tree = parse_structure(normalized_md)
    chapter = tree[0]
    assert len(chapter.children) == 2
    assert [c.title for c in chapter.children] == ["3.1 传输线方程", "3.2 特性阻抗"]


def test_subsection_under_31(normalized_md: str):
    tree = parse_structure(normalized_md)
    sec31 = tree[0].children[0]
    assert len(sec31.children) == 1
    assert sec31.children[0].title == "3.1.1 解的形式"
    assert sec31.children[0].level == 3


def test_section_path_property(normalized_md: str):
    tree = parse_structure(normalized_md)
    sec311 = tree[0].children[0].children[0]
    assert sec311.path == ["第3章 传输线", "3.1 传输线方程", "3.1.1 解的形式"]


def test_char_range_covers_all(normalized_md: str):
    tree = parse_structure(normalized_md)
    chapter = tree[0]
    start, end = chapter.char_range
    assert start == 0
    assert end == len(normalized_md)


def test_leaf_content_includes_formula(normalized_md: str):
    tree = parse_structure(normalized_md)
    sec32 = tree[0].children[1]
    body = normalized_md[sec32.char_range[0] : sec32.char_range[1]]
    assert "Z_0 = \\sqrt" in body
    assert "<!--formula-id:3-3-->" in body
