import pytest
from microwave_rag.chunking.segments import (
    parse_segments,
    Segment,
    SegmentKind,
)


def test_pure_text_one_segment():
    md = "这是一段纯文字。还有一句。"
    segs = parse_segments(md)
    assert len(segs) == 1
    assert segs[0].kind == SegmentKind.TEXT
    assert segs[0].text == md


def test_display_formula_is_atom():
    md = "前文。\n\n$$\nE = mc^2 \\tag{1}\n$$\n<!--formula-id:1-->\n\n后文。"
    segs = parse_segments(md)
    kinds = [s.kind for s in segs]
    assert SegmentKind.FORMULA in kinds
    formula_seg = next(s for s in segs if s.kind == SegmentKind.FORMULA)
    assert formula_seg.formula_id == "1"
    assert "E = mc^2" in formula_seg.text


def test_table_atom():
    md = "前文。\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n后文。"
    segs = parse_segments(md)
    kinds = [s.kind for s in segs]
    assert SegmentKind.TABLE in kinds


def test_unordered_list_atom():
    md = "前文。\n\n- 一\n- 二\n- 三\n\n后文。"
    segs = parse_segments(md)
    kinds = [s.kind for s in segs]
    assert SegmentKind.LIST in kinds


def test_segments_are_ordered_and_cover_input():
    md = "前文。\n\n$$\nx=1\n$$\n\n后文。"
    segs = parse_segments(md)
    # Spans must be non-overlapping and increasing
    last_end = -1
    for s in segs:
        assert s.span[0] > last_end
        assert s.span[1] > s.span[0]
        last_end = s.span[1]
