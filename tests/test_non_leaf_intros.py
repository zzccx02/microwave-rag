# tests/test_non_leaf_intros.py
from microwave_rag.preprocessing import parse_structure
from microwave_rag.chunking.schema import build_chunks


class FakeTok:
    def encode(self, s, add_special_tokens=False):
        return list(range(len(s)))


def test_non_leaf_intro_becomes_pseudo_leaf():
    """A `## Section` with intro text before `### Subsection` must produce a
    parent chunk for that intro, not drop it."""
    md = (
        "# 第一章 概论\n\n"
        "## 1.1 引言\n\n"
        "这是 1.1 节的引言段落，必须被切块。它不属于任何子节。\n"
        "继续讨论。\n\n"
        "### 1.1.1 子节\n\n"
        "子节内容。\n\n"
        "## 1.2 结论\n\n"
        "结论内容。\n"
    )
    sections = parse_structure(md)
    parents, _ = build_chunks(
        md=md,
        sections=sections,
        tokenizer=FakeTok(),
        target_tokens=200,
        max_tokens=400,
        min_tokens=10,
    )
    parent_paths_last = [p.section_path[-1] for p in parents]
    # Three leaves: 1.1 (pseudo-leaf for intro), 1.1.1 (real leaf), 1.2 (real leaf)
    assert parent_paths_last.count("1.1 引言") == 1, f"got {parent_paths_last}"
    assert "1.1.1 子节" in parent_paths_last
    assert "1.2 结论" in parent_paths_last


def test_pseudo_leaf_content_excludes_subsection_text():
    """The pseudo-leaf's content must STOP before the first subsection."""
    md = (
        "# 章\n\n"
        "## 节\n\n"
        "intro text only\n\n"
        "### 子节\n\n"
        "subsection text\n"
    )
    sections = parse_structure(md)
    parents, _ = build_chunks(
        md=md, sections=sections, tokenizer=FakeTok(),
        target_tokens=100, max_tokens=200, min_tokens=5,
    )
    pseudo = next(p for p in parents if p.section_path[-1] == "节")
    assert "intro text only" in pseudo.content
    assert "subsection text" not in pseudo.content


def test_pseudo_leaf_id_distinct_from_real_subsection():
    """The pseudo-leaf parent_id must not collide with any real-leaf parent_id."""
    md = (
        "# 章\n\n"
        "## 节\n\n"
        "intro\n\n"
        "### 子节\n\n"
        "child\n"
    )
    sections = parse_structure(md)
    parents, _ = build_chunks(
        md=md, sections=sections, tokenizer=FakeTok(),
        target_tokens=100, max_tokens=200, min_tokens=5,
    )
    ids = [p.id for p in parents]
    assert len(ids) == len(set(ids)), f"duplicate parent ids: {ids}"


def test_section_with_no_intro_does_not_emit_pseudo_leaf():
    """If a non-leaf section has nothing between heading and first child
    (only a blank line), no pseudo-leaf is emitted."""
    md = (
        "# 章\n\n"
        "## 节\n\n"
        "### 子节\n\n"
        "content\n"
    )
    sections = parse_structure(md)
    parents, _ = build_chunks(
        md=md, sections=sections, tokenizer=FakeTok(),
        target_tokens=100, max_tokens=200, min_tokens=5,
    )
    titles = [p.section_path[-1] for p in parents]
    # Only the real leaf
    assert titles == ["子节"]


def test_real_chapter_has_more_chunks_after_fix(fixtures_dir):
    """Regression: prepare_md + build_chunks on real_excerpt.md (which has
    intro paragraphs at multiple non-leaf sections) emits MORE parents
    than the bare leaf-only count."""
    from microwave_rag.preprocessing import prepare_md, parse_structure
    raw = (fixtures_dir / "real_excerpt.md").read_text(encoding="utf-8")
    out = prepare_md(raw)
    sections = parse_structure(out)
    parents, _ = build_chunks(
        md=out, sections=sections, tokenizer=FakeTok(),
        target_tokens=400, max_tokens=1500, min_tokens=80,
    )
    # The fixture has chapter (## 第三章) and two leaf-style sections (### § 3.1, ### § 3.2)
    # After heading-shift in prepare_md, chapter becomes #, sections become ##.
    # Chapter has intro text "前面已指出..." between # 第三章 heading and first ## § 3.1 ->
    # one pseudo-leaf. Plus two real leaves. Expect 3 parents.
    assert len(parents) >= 3
    titles = [p.section_path[-1] for p in parents]
    # Chapter intro pseudo-leaf has the chapter title
    assert any("第三章" in t for t in titles)
