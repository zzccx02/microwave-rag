# tests/test_rrf.py
from microwave_rag.retrieval.rrf import rrf_fuse


def test_single_list_passthrough_keeps_order():
    res = rrf_fuse([("a", 0.9, {}), ("b", 0.5, {})], k=60)
    assert [r[0] for r in res] == ["a", "b"]


def test_two_lists_fuse_by_inverse_rank():
    a = [("x", 1.0, {"id": "x"}), ("y", 0.9, {"id": "y"}), ("z", 0.8, {"id": "z"})]
    b = [("z", 0.95, {"id": "z"}), ("y", 0.85, {"id": "y"}), ("w", 0.5, {"id": "w"})]
    out = rrf_fuse(a, b, k=60)
    ids = [r[0] for r in out]
    # y appears in both rank 2 -> highest fused score; z appears at ranks 3+1; x and w only once
    assert ids[0] in {"y", "z"}
    assert "x" in ids
    assert "w" in ids
    # Per-list weights default to 1.0; fused score is sum of 1/(60+rank)
    # y = 1/62 + 1/62 ≈ 0.0323
    # z = 1/63 + 1/61 ≈ 0.0322
    # so y > z
    assert ids[0] == "y"


def test_weights_apply():
    a = [("x", 0.0, {"id": "x"}), ("y", 0.0, {"id": "y"})]
    b = [("y", 0.0, {"id": "y"}), ("x", 0.0, {"id": "x"})]
    # default weights → x and y tied at the same fused score, order is by id insertion
    # weight a=2.0 gives x extra weight at rank 0
    res = rrf_fuse(a, b, k=60, weights=(2.0, 1.0))
    # x's score = 2 * 1/61 + 1 * 1/62, y's = 2 * 1/62 + 1 * 1/61
    # x > y because rank-0 is weighted more
    assert res[0][0] == "x"


def test_payloads_preserved():
    a = [("x", 0.5, {"id": "x", "content": "from a"})]
    b = [("x", 0.5, {"id": "x", "content": "from b", "extra": 1})]
    res = rrf_fuse(a, b)
    assert res[0][0] == "x"
    payload = res[0][2]
    assert payload.get("content") == "from a" or payload.get("content") == "from b"
    # First-seen payload wins (a comes first in args)
    assert payload["content"] == "from a"


def test_empty_lists_handled():
    res = rrf_fuse([], [], [("x", 0.1, {"id": "x"})])
    assert [r[0] for r in res] == ["x"]


def test_returns_top_k_when_specified():
    a = [(f"id{i}", 1.0, {"id": f"id{i}"}) for i in range(10)]
    res = rrf_fuse(a, top_k=3)
    assert len(res) == 3
