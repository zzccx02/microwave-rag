# tests/test_query_pipeline.py
from unittest.mock import MagicMock
from microwave_rag.pipeline.query import QueryPipeline


def test_query_returns_full_structured_output():
    retriever = MagicMock()
    retriever.search.return_value = [
        ("c1", 0.9, {
            "id": "c1", "parent_id": "p1", "content": "特性阻抗 Z_0 = sqrt(L/C)",
            "context_summary": "", "formulas_contained": [], "formulas_referenced": [],
            "section_path": ["第3章", "3.2"], "token_count": 30,
        }),
    ]
    builder = MagicMock()
    builder.build.return_value = {
        "text": "### 第3章 3.2\n[chunk: c1]\n特性阻抗 Z_0 = sqrt(L/C)",
        "provenance": [{
            "kind": "child", "chunk_id": "c1",
            "section_path": ["第3章", "3.2"], "source_chunk_id": "c1", "tokens": 30,
        }],
        "tokens_used": 30, "tokens_budget": 8000,
    }
    generator = MagicMock()
    generator.generate.return_value = {
        "answer": "$Z_0$ 由 L、C 决定 [chunk: c1]。",
        "raw": "$Z_0$ 由 L、C 决定 [chunk: c1]。",
    }

    pipeline = QueryPipeline(
        retriever=retriever, context_builder=builder, generator=generator,
        chunks_by_id={"c1": retriever.search.return_value[0][2]},
    )
    out = pipeline.query("什么是特性阻抗")

    assert out["answer"].startswith("$Z_0$")
    assert isinstance(out["citations"], list)
    assert len(out["citations"]) >= 1
    assert out["citations"][0]["chunk_id"] == "c1"
    assert "trace" in out
    assert out["trace"]["retrieved_count"] == 1
    assert out["trace"]["context_tokens"] == 30


def test_empty_retrieval_short_circuits():
    retriever = MagicMock()
    retriever.search.return_value = []
    builder = MagicMock()
    generator = MagicMock()
    pipeline = QueryPipeline(
        retriever=retriever, context_builder=builder, generator=generator,
        chunks_by_id={},
    )
    out = pipeline.query("不存在的问题")
    assert out["answer"]  # non-empty default fallback
    assert out["citations"] == []
    builder.build.assert_not_called()
    generator.generate.assert_not_called()
