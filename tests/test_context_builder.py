# tests/test_context_builder.py
from microwave_rag.generation.context_builder import ContextBuilder


class FakeTok:
    def encode(self, s, add_special_tokens=False):
        return list(range(len(s)))


def _child(cid, parent_id, content, refs=None, contained=None, path=None):
    return {
        "id": cid,
        "parent_id": parent_id,
        "content": content,
        "context_summary": "",
        "formulas_contained": contained or [],
        "formulas_referenced": refs or [],
        "section_path": path or ["第3章", "3.1"],
        "token_count": len(content),
    }


def _parent(pid, content, path=None):
    return {
        "id": pid,
        "content": content,
        "section_path": path or ["第3章", "3.1"],
        "token_count": len(content),
    }


def test_simple_passthrough_when_budget_tight():
    chunks = [_child("c1", "p1", "短内容")]
    parents_by_id = {"p1": _parent("p1", "全节内容包括 c1 和别的")}
    formula_index = {}

    builder = ContextBuilder(
        parents_by_id=parents_by_id, chunks_by_id={"c1": chunks[0]},
        formula_index=formula_index, tokenizer=FakeTok(),
        max_tokens=10,  # below parent size
    )
    out = builder.build([(c["id"], 0.9, c) for c in chunks])
    # parent doesn't fit, only child returned
    assert "短内容" in out["text"]
    assert "全节内容" not in out["text"]


def test_parent_fill_when_budget_allows():
    chunks = [_child("c1", "p1", "短")]
    parents_by_id = {"p1": _parent("p1", "前文 短 后文。")}
    builder = ContextBuilder(
        parents_by_id=parents_by_id, chunks_by_id={"c1": chunks[0]},
        formula_index={}, tokenizer=FakeTok(),
        max_tokens=200,
    )
    out = builder.build([(c["id"], 0.9, c) for c in chunks])
    assert "前文" in out["text"]


def test_formula_reference_pulled_via_reverse_index():
    chunks = [_child("c1", "p1", "代入式(3-15)即可", refs=["3-15"])]
    parents_by_id = {"p1": _parent("p1", "代入式(3-15)即可")}
    referenced_chunk = _child("c2", "p2", "$$Z_0=\\sqrt{L/C}\\tag{3-15}$$", contained=["3-15"])
    formula_index = {"3-15": {"chunk_id": "c2", "parent_id": "p2", "duplicates": []}}
    builder = ContextBuilder(
        parents_by_id={**parents_by_id, "p2": _parent("p2", referenced_chunk["content"])},
        chunks_by_id={"c1": chunks[0], "c2": referenced_chunk},
        formula_index=formula_index, tokenizer=FakeTok(),
        max_tokens=500,
    )
    out = builder.build([(c["id"], 0.9, c) for c in chunks])
    assert "Z_0=\\sqrt" in out["text"]
    assert "[公式 (3-15)]" in out["text"] or "(3-15)" in out["text"]


def test_orders_by_section_path():
    a = _child("c1", "p1", "ch3 sec2", path=["第3章", "3.2 节"])
    b = _child("c2", "p2", "ch3 sec1", path=["第3章", "3.1 节"])
    parents = {
        "p1": _parent("p1", "ch3 sec2", path=a["section_path"]),
        "p2": _parent("p2", "ch3 sec1", path=b["section_path"]),
    }
    builder = ContextBuilder(
        parents_by_id=parents,
        chunks_by_id={"c1": a, "c2": b},
        formula_index={}, tokenizer=FakeTok(),
        max_tokens=500,
    )
    # input order is 3.2 then 3.1; output should reorder to 3.1 then 3.2
    out = builder.build([(a["id"], 0.9, a), (b["id"], 0.85, b)])
    pos1 = out["text"].find("ch3 sec1")
    pos2 = out["text"].find("ch3 sec2")
    assert 0 <= pos1 < pos2


def test_missing_formula_chunk_skipped_gracefully():
    chunks = [_child("c1", "p1", "代入式(3-99)", refs=["3-99"])]
    parents_by_id = {"p1": _parent("p1", "代入式(3-99)")}
    formula_index = {"3-99": {"chunk_id": "c-ghost", "parent_id": "p-ghost", "duplicates": []}}
    builder = ContextBuilder(
        parents_by_id=parents_by_id, chunks_by_id={"c1": chunks[0]},
        formula_index=formula_index, tokenizer=FakeTok(),
        max_tokens=500,
    )
    out = builder.build([(c["id"], 0.9, c) for c in chunks])
    # didn't crash; original content still present
    assert "代入式(3-99)" in out["text"]


def test_provenance_records_each_unit():
    chunks = [_child("c1", "p1", "x")]
    builder = ContextBuilder(
        parents_by_id={"p1": _parent("p1", "x")},
        chunks_by_id={"c1": chunks[0]},
        formula_index={}, tokenizer=FakeTok(),
        max_tokens=100,
    )
    out = builder.build([(c["id"], 0.9, c) for c in chunks])
    assert isinstance(out["provenance"], list)
    assert any(p["chunk_id"] == "c1" for p in out["provenance"])


def test_marker_in_text_matches_provenance_chunk_id():
    """The [chunk: X] marker rendered in context MUST equal provenance.chunk_id
    so that citation extraction can map LLM citations back to provenance."""
    chunks = [_child("c1", "p1", "短")]
    builder = ContextBuilder(
        parents_by_id={"p1": _parent("p1", "前文 短 后文。")},
        chunks_by_id={"c1": chunks[0]},
        formula_index={}, tokenizer=FakeTok(),
        max_tokens=200,
    )
    out = builder.build([(c["id"], 0.9, c) for c in chunks])
    # parent gets upgraded; its rendered marker must still be c1, not p1
    assert "[chunk: c1]" in out["text"]
    assert "[chunk: p1]" not in out["text"]
    # provenance chunk_id matches the marker
    assert out["provenance"][0]["chunk_id"] == "c1"
