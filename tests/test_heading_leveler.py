from microwave_rag.preprocessing import normalize_heading_levels


def test_no_headings_unchanged():
    md = "no headings here\nplain text"
    assert normalize_heading_levels(md) == md


def test_already_at_level_1_unchanged():
    md = "# Top\n\n## Sub"
    assert normalize_heading_levels(md) == md


def test_shift_when_min_is_2():
    md = "## 第三章 概论\n\n### § 3.1 引言\n\n#### 3.1.1 子节"
    out = normalize_heading_levels(md)
    assert out.startswith("# 第三章")
    assert "## § 3.1" in out
    assert "### 3.1.1" in out


def test_idempotent():
    md = "## A\n\n### B"
    once = normalize_heading_levels(md)
    twice = normalize_heading_levels(once)
    assert once == twice


def test_preserves_body_text():
    md = "## Title\n\nbody with # hash and ## not heading"
    out = normalize_heading_levels(md)
    assert "# Title" in out
    # in-body hashes (not at start of line after newline) should be preserved
    assert "body with # hash and ## not heading" in out
