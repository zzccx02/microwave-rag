import pytest
from microwave_rag.chunking.schema import FinalChild
from microwave_rag.chunking.enricher import enrich_with_context


class StubLLM:
    def __init__(self):
        self.calls = []

    def generate(self, system, user, max_tokens, temperature):
        self.calls.append({"system": system, "user": user, "max_tokens": max_tokens})
        return f"[摘要] 共 {len(user)} 字"


def _child(content="一段示例", path=None):
    return FinalChild(
        id="child.x.000",
        parent_id="parent.x",
        section_path=path or ["第1章", "1.1 节"],
        content=content,
        context_summary="",
        formulas_contained=[],
        formulas_referenced=[],
        referenced_prev_formula_ids=[],
        char_range=(0, len(content)),
        token_count=len(content),
    )


def test_enrich_fills_context_summary():
    llm = StubLLM()
    children = [_child(), _child("第二段")]
    enriched = enrich_with_context(
        children, llm=llm, prompt_template="路径{section_path}\n正文{content}",
        max_tokens=120,
    )
    assert all(c.context_summary.startswith("[摘要]") for c in enriched)
    assert len(llm.calls) == 2


def test_enrich_skips_already_filled():
    llm = StubLLM()
    c = _child()
    c.context_summary = "已有摘要"
    out = enrich_with_context(
        [c], llm=llm, prompt_template="x", max_tokens=120,
    )
    assert out[0].context_summary == "已有摘要"
    assert llm.calls == []


def test_enrich_uses_section_path_in_prompt():
    llm = StubLLM()
    c = _child(path=["第3章 传输线", "3.2 特性阻抗"])
    enrich_with_context(
        [c], llm=llm,
        prompt_template="P:{section_path}\nC:{content}", max_tokens=120,
    )
    assert "第3章 传输线 > 3.2 特性阻抗" in llm.calls[0]["user"]
