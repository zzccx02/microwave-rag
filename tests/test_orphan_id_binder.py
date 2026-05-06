from microwave_rag.preprocessing import bind_orphan_ids


def test_orphan_id_bound():
    md = "前文。\n\n$$\n\\frac{a}{b}\n$$\n\n(3.2.6):\n\n后文"
    out = bind_orphan_ids(md)
    assert "<!--formula-id:3.2.6-->" in out


def test_existing_comment_not_duplicated():
    md = "$$\nx = 1\n$$\n<!--formula-id:1-->\n\n(3.2.6):"
    out = bind_orphan_ids(md)
    # Original comment kept; the (3.2.6) on its own does not bind to a different block
    assert out.count("<!--formula-id:") == 1
    assert "<!--formula-id:1-->" in out


def test_list_marker_not_bound():
    # (1) followed by content text on the SAME line should NOT be treated as orphan ID
    md = "$$\nx = 1\n$$\n\n(1)小信号假定\n\n后文"
    out = bind_orphan_ids(md)
    assert "<!--formula-id:" not in out


def test_cjk_parens_supported():
    md = "$$\nx\n$$\n\n（3.2.6）\n"
    out = bind_orphan_ids(md)
    assert "<!--formula-id:3.2.6-->" in out


def test_orphan_with_trailing_colon():
    md = "$$\ny\n$$\n\n(3.2.6):\n"
    out = bind_orphan_ids(md)
    assert "<!--formula-id:3.2.6-->" in out
