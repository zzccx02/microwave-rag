from microwave_rag.preprocessing import normalize_delimiters


def test_display_block_converted():
    md = "前文\n\n\\[\nE = mc^2\n\\]\n\n后文"
    out = normalize_delimiters(md)
    assert "$$" in out
    assert "\\[" not in out and "\\]" not in out
    assert "E = mc^2" in out


def test_inline_converted():
    md = "speed is \\( c \\) constant"
    out = normalize_delimiters(md)
    assert "$c$" in out
    assert "\\(" not in out


def test_multiline_display_with_tag():
    md = "\\[\n\\frac{a}{b} \\tag{3.2.1}\n\\]"
    out = normalize_delimiters(md)
    assert out.startswith("$$")
    assert out.endswith("$$")
    assert "\\tag{3.2.1}" in out


def test_idempotent():
    md = "\\[ x = 1 \\] and \\( y \\)"
    once = normalize_delimiters(md)
    twice = normalize_delimiters(once)
    assert once == twice


def test_inline_with_nested_braces():
    # mathpix often outputs \( \left\{ ... \right\} \)
    md = r"... \( \left\{ {A}_{1}\right\} \) ..."
    out = normalize_delimiters(md)
    assert "$\\left\\{ {A}_{1}\\right\\}$" in out
