from microwave_rag.preprocessing import parse_structure
from microwave_rag.chunking.segments import parse_segments
from microwave_rag.chunking.splitter import split_into_chunks
from microwave_rag.chunking.schema import build_chunks, ParentChunk, FinalChild


class FakeTok:
    def encode(self, s, add_special_tokens=False):
        return list(range(len(s)))


def test_build_chunks_emits_parents_for_each_leaf():
    md = "# 第1章 概论\n\n## 1.1 引言\n\n短引言段。\n\n## 1.2 历史\n\n短历史段。"
    sections = parse_structure(md)
    parents, children = build_chunks(
        md=md, sections=sections, tokenizer=FakeTok(),
        target_tokens=100, max_tokens=200, min_tokens=5,
    )
    leaf_titles = {p.section_path[-1] for p in parents}
    assert "1.1 引言" in leaf_titles
    assert "1.2 历史" in leaf_titles


def test_child_links_to_parent():
    md = "# 第1章\n\n## 1.1 节\n\n" + "句子。" * 50
    sections = parse_structure(md)
    parents, children = build_chunks(
        md=md, sections=sections, tokenizer=FakeTok(),
        target_tokens=30, max_tokens=80, min_tokens=5,
    )
    parent_ids = {p.id for p in parents}
    for c in children:
        assert c.parent_id in parent_ids


def test_chunk_ids_are_deterministic_and_unique():
    md = "# 第1章\n\n## 1.1 节\n\n" + "句子。" * 30
    sections = parse_structure(md)
    p1, c1 = build_chunks(md=md, sections=sections, tokenizer=FakeTok(),
                          target_tokens=30, max_tokens=80, min_tokens=5)
    p2, c2 = build_chunks(md=md, sections=sections, tokenizer=FakeTok(),
                          target_tokens=30, max_tokens=80, min_tokens=5)
    assert [c.id for c in c1] == [c.id for c in c2]
    assert len({c.id for c in c1}) == len(c1)
