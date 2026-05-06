from microwave_rag.chunking.schema import FinalChild
from microwave_rag.chunking.formula_indexer import build_formula_index


def _child(cid, contained, referenced):
    return FinalChild(
        id=cid, parent_id="p", section_path=["c"], content="x",
        context_summary="", formulas_contained=contained,
        formulas_referenced=referenced, referenced_prev_formula_ids=[],
        char_range=(0, 1), token_count=1,
    )


def test_index_maps_formula_id_to_chunk():
    children = [
        _child("c1", contained=["3-1", "3-2"], referenced=[]),
        _child("c2", contained=["3-3"], referenced=["3-1"]),
    ]
    idx = build_formula_index(children)
    assert idx["3-1"]["chunk_id"] == "c1"
    assert idx["3-2"]["chunk_id"] == "c1"
    assert idx["3-3"]["chunk_id"] == "c2"


def test_duplicate_formula_id_keeps_first_logged():
    children = [
        _child("c1", contained=["3-1"], referenced=[]),
        _child("c2", contained=["3-1"], referenced=[]),
    ]
    idx = build_formula_index(children)
    # Earliest chunk wins; duplicates surfaced in 'duplicates' list
    assert idx["3-1"]["chunk_id"] == "c1"
    assert "c2" in idx["3-1"]["duplicates"]
