# tests/test_bm25_index.py
from pathlib import Path
import pytest
from microwave_rag.indexing.bm25_index import (
    BM25Index,
    tokenize_for_bm25,
)


def test_tokenize_simple_chinese():
    tokens = tokenize_for_bm25("这是测试文本")
    assert "测试" in tokens or "测试文本" in "".join(tokens)


def test_tokenize_preserves_display_formula_as_atom():
    text = "前文 $$ Z_0 = \\sqrt{L/C} $$ 后文"
    tokens = tokenize_for_bm25(text)
    assert "$$ Z_0 = \\sqrt{L/C} $$" in tokens


def test_tokenize_preserves_inline_formula_as_atom():
    text = "已知 $\\beta = \\omega \\sqrt{LC}$ 求解"
    tokens = tokenize_for_bm25(text)
    assert "$\\beta = \\omega \\sqrt{LC}$" in tokens


def test_index_search_returns_chunk_ids_ordered():
    chunks = [
        {"id": "c1", "content": "传输线特性阻抗的定义"},
        {"id": "c2", "content": "驻波比与反射系数的关系"},
        {"id": "c3", "content": "微波频段的定义与范围"},
    ]
    idx = BM25Index(chunks=chunks)
    results = idx.search("特性阻抗", top_k=2)
    assert len(results) == 2
    assert results[0][0] == "c1"
    assert results[0][1] > results[1][1]


def test_index_save_and_load_roundtrip(tmp_path: Path):
    chunks = [{"id": "c1", "content": "传输线"}, {"id": "c2", "content": "驻波"}]
    idx = BM25Index(chunks=chunks)
    p = tmp_path / "bm25.pkl"
    idx.save(p)
    assert p.exists()

    loaded = BM25Index.load(p)
    assert loaded.chunk_ids == idx.chunk_ids
    out_orig = idx.search("传输线", top_k=2)
    out_loaded = loaded.search("传输线", top_k=2)
    assert [r[0] for r in out_orig] == [r[0] for r in out_loaded]


def test_empty_chunks_raises():
    with pytest.raises(ValueError):
        BM25Index(chunks=[])
