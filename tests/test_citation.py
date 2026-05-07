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
    answer = "[chunk: c1] foo"
    provenance = [_prov("c1", ["A"])]
    long_content = "x" * 5000
    chunks_by_id = {"c1": {"id": "c1", "content": long_content}}
    cites = extract_citations(answer, provenance, chunks_by_id)
    assert len(cites[0]["snippet"]) <= 220


def test_dedupes_repeated_chunks_in_answer():
    answer = "[chunk: c1] xxx [chunk: c1] yyy"
    provenance = [_prov("c1", ["A"])]
    chunks_by_id = {"c1": {"id": "c1", "content": "ok"}}
    cites = extract_citations(answer, provenance, chunks_by_id)
    assert sum(1 for c in cites if c["chunk_id"] == "c1") == 1
