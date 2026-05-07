from microwave_rag.generation.citation import extract_citations


def _prov(chunk_id, section_path, source_chunk_id=None):
    return {
        "kind": "child",
        "chunk_id": chunk_id,
        "section_path": section_path,
        "source_chunk_id": source_chunk_id or chunk_id,
        "tokens": 100,
    }


def test_explicit_chunk_marker_in_answer():
    """If the answer references [chunk: id] explicitly, that's a citation."""
    answer = "传输线特性阻抗 [chunk: child.abc.000] 由 L 和 C 决定。"
    provenance = [
        _prov("child.abc.000", ["第3章", "3.2 特性阻抗"]),
        _prov("child.def.001", ["第3章", "3.3 反射系数"]),
    ]
    chunks_by_id = {
        "child.abc.000": {"content": "特性阻抗 Z_0 = sqrt(L/C) ...", "id": "child.abc.000"},
        "child.def.001": {"content": "...", "id": "child.def.001"},
    }
    cites = extract_citations(answer, provenance, chunks_by_id)
    assert len(cites) >= 1
    assert any(c["chunk_id"] == "child.abc.000" for c in cites)
    abc = next(c for c in cites if c["chunk_id"] == "child.abc.000")
    assert abc["section_path"] == ["第3章", "3.2 特性阻抗"]
    assert "snippet" in abc


def test_section_reference_in_answer():
    """Answer mentions '第3章 3.2 节' — match by section path."""
    answer = "根据第3章 3.2 特性阻抗节，特性阻抗由几何参数决定。"
    provenance = [
        _prov("c1", ["第3章", "3.2 特性阻抗"]),
        _prov("c2", ["第3章", "3.4 驻波"]),
    ]
    chunks_by_id = {
        "c1": {"id": "c1", "content": "..."},
        "c2": {"id": "c2", "content": "..."},
    }
    cites = extract_citations(answer, provenance, chunks_by_id)
    assert any(c["chunk_id"] == "c1" for c in cites)


def test_fallback_to_all_provenance_when_no_explicit_markers():
    """If the answer has no markers, return all provenance items as citations."""
    answer = "答案文字。"
    provenance = [
        _prov("c1", ["第3章", "3.2"]),
        _prov("c2", ["第3章", "3.3"]),
    ]
    chunks_by_id = {"c1": {"id": "c1", "content": "x"}, "c2": {"id": "c2", "content": "y"}}
    cites = extract_citations(answer, provenance, chunks_by_id)
    # both items returned
    ids = [c["chunk_id"] for c in cites]
    assert "c1" in ids and "c2" in ids


def test_snippet_is_bounded_length():
    """Default snippet cap is 1500 chars (one chunk's worth) so most are uncut."""
    answer = "[chunk: c1] foo"
    provenance = [_prov("c1", ["A"])]
    long_content = "x" * 5000
    chunks_by_id = {"c1": {"id": "c1", "content": long_content}}
    cites = extract_citations(answer, provenance, chunks_by_id)
    # 1500 chars + the "…" ellipsis
    assert len(cites[0]["snippet"]) <= 1501
    assert cites[0]["snippet"].endswith("…")


def test_full_content_field_returned_uncut():
    """The `content` field returns the FULL chunk content (no length cap),
    so the verifier UI can show the entire cited passage."""
    answer = "[chunk: c1]"
    provenance = [_prov("c1", ["A"])]
    long_content = "x" * 5000
    chunks_by_id = {"c1": {"id": "c1", "content": long_content}}
    cites = extract_citations(answer, provenance, chunks_by_id)
    assert "content" in cites[0]
    assert len(cites[0]["content"]) == 5000
    assert "…" not in cites[0]["content"]


def test_internal_markers_stripped_from_snippet_and_content():
    """`<!--formula-id:X-->` and `<!--prev-formulas:...-->` are pipeline-internal
    markers and must not leak into user-facing strings."""
    answer = "[chunk: c1]"
    provenance = [_prov("c1", ["A"])]
    raw = (
        "<!--formula-id:3.2.5-->"
        "本节讨论传输线方程。\n\n"
        "<!--prev-formulas:3.2.1,3.2.2-->\n"
        "代入式(3.2.1)即可。"
    )
    chunks_by_id = {"c1": {"id": "c1", "content": raw}}
    cites = extract_citations(answer, provenance, chunks_by_id)
    assert "<!--formula-id" not in cites[0]["snippet"]
    assert "<!--prev-formulas" not in cites[0]["snippet"]
    assert "<!--formula-id" not in cites[0]["content"]
    assert "<!--prev-formulas" not in cites[0]["content"]
    # The actual prose remains
    assert "传输线方程" in cites[0]["content"]
    assert "代入式(3.2.1)" in cites[0]["content"]


def test_dedupes_repeated_chunks_in_answer():
    answer = "[chunk: c1] xxx [chunk: c1] yyy"
    provenance = [_prov("c1", ["A"])]
    chunks_by_id = {"c1": {"id": "c1", "content": "ok"}}
    cites = extract_citations(answer, provenance, chunks_by_id)
    assert sum(1 for c in cites if c["chunk_id"] == "c1") == 1


def test_dollar_glued_to_chinese_gets_blank_lines():
    """Mathpix output frequently emits `中文文字$$\\n\\formula...` with no blank
    line — markdown renderers won't recognize the display block. Cleaned
    content must have a blank line before and after every `$$`."""
    answer = "[chunk: c1]"
    provenance = [_prov("c1", ["A"])]
    raw = "由有源麦克斯韦方程$$\n\\nabla \\times E = 0\n$$后续文字。"
    chunks_by_id = {"c1": {"id": "c1", "content": raw}}
    cites = extract_citations(answer, provenance, chunks_by_id)
    cleaned = cites[0]["content"]
    # A blank line must precede the first $$
    assert "由有源麦克斯韦方程\n\n$$" in cleaned
    # And follow the closing $$
    assert "$$\n\n后续文字" in cleaned


def test_adjacent_dollar_pairs_get_split():
    """`$$$$` between two glued formulas must become `$$\\n\\n$$`."""
    answer = "[chunk: c1]"
    provenance = [_prov("c1", ["A"])]
    raw = "$$\n\\nabla A\n$$$$\n\\nabla B\n$$"
    chunks_by_id = {"c1": {"id": "c1", "content": raw}}
    cites = extract_citations(answer, provenance, chunks_by_id)
    cleaned = cites[0]["content"]
    assert "$$$$" not in cleaned
    # After splitting, two distinct $$ blocks separated by blank line
    assert cleaned.count("$$") == 4


def test_consecutive_blocks_get_blank_line_between():
    """Two display blocks separated only by single newline must get a blank
    line inserted (markdown spec requires it for KaTeX recognition)."""
    answer = "[chunk: c1]"
    provenance = [_prov("c1", ["A"])]
    raw = "$$\nA = 1\n$$\n$$\nB = 2\n$$"
    chunks_by_id = {"c1": {"id": "c1", "content": raw}}
    cites = extract_citations(answer, provenance, chunks_by_id)
    cleaned = cites[0]["content"]
    # Pattern $$\n$$ (two newlines = no blank between) should not appear
    assert "$$\n$$" not in cleaned
    # Both formulas preserved
    assert "A = 1" in cleaned and "B = 2" in cleaned


def test_normalization_idempotent():
    """Running clean twice must not corrupt already-normalized content."""
    answer = "[chunk: c1]"
    provenance = [_prov("c1", ["A"])]
    raw = "前文。\n\n$$\nE = mc^2 \\tag{1}\n$$\n\n后文。"
    chunks_by_id = {"c1": {"id": "c1", "content": raw}}
    cites_once = extract_citations(answer, provenance, chunks_by_id)
    once = cites_once[0]["content"]
    # Feed the cleaned output back through to verify idempotence
    chunks_by_id_again = {"c1": {"id": "c1", "content": once}}
    cites_twice = extract_citations(answer, provenance, chunks_by_id_again)
    assert cites_twice[0]["content"] == once
