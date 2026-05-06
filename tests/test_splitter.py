import pytest
from microwave_rag.chunking.segments import parse_segments
from microwave_rag.chunking.splitter import split_into_chunks, ChildChunk


class FakeTokenizer:
    """1 token per character for predictable testing."""
    def encode(self, s, add_special_tokens=False):
        return list(range(len(s)))


@pytest.fixture
def tk():
    return FakeTokenizer()


def test_short_input_one_chunk(tk):
    md = "短文一句。短文二句。"
    segs = parse_segments(md)
    chunks = split_into_chunks(segs, tokenizer=tk, target_tokens=100, max_tokens=200, min_tokens=5)
    assert len(chunks) == 1
    assert chunks[0].text.strip() == md


def test_formula_block_never_split(tk):
    text = "前文。" * 100
    formula = "$$\nx=y+z\n$$\n<!--formula-id:1-->"
    md = text + "\n\n" + formula + "\n\n" + text
    segs = parse_segments(md)
    chunks = split_into_chunks(
        segs, tokenizer=tk, target_tokens=120, max_tokens=300, min_tokens=20,
    )
    # Every formula occurrence must be intact in exactly one chunk
    formula_count = sum(c.text.count("$$\nx=y+z") for c in chunks)
    assert formula_count == 1
    for c in chunks:
        assert c.text.count("$$") % 2 == 0


def test_glue_phrase_prevents_split_before(tk):
    # Long enough to force a split, with a glue word right at the boundary
    md = "句一。" * 30 + "因此可以推出结论。" + "句尾。" * 20
    segs = parse_segments(md)
    chunks = split_into_chunks(
        segs,
        tokenizer=tk,
        target_tokens=80,
        max_tokens=200,
        min_tokens=10,
        glue_phrases=["因此"],
    )
    # The "因此..." sentence must not start a chunk (it should glue to predecessor)
    for c in chunks:
        assert not c.text.lstrip().startswith("因此")


def test_overlap_sentence_carried_over(tk):
    md = "甲。" * 50 + "乙。" * 50
    segs = parse_segments(md)
    chunks = split_into_chunks(
        segs,
        tokenizer=tk,
        target_tokens=40,
        max_tokens=80,
        min_tokens=10,
        overlap_sentences=1,
    )
    assert len(chunks) >= 2
    # The 2nd chunk should start with the last sentence of the 1st (overlap)
    last_of_first = chunks[0].text.rstrip().rstrip("。").split("。")[-1]
    assert last_of_first in chunks[1].text


def test_prev_formulas_marker_emitted(tk):
    md = "前。" * 30 + "\n\n$$\nA \\tag{1}\n$$\n<!--formula-id:1-->\n\n" + "后。" * 80
    segs = parse_segments(md)
    chunks = split_into_chunks(
        segs, tokenizer=tk, target_tokens=50, max_tokens=120, min_tokens=10,
    )
    # If split happens after the formula, the chunk after must carry prev-formulas marker
    after = [c for c in chunks if "<!--formula-id:1-->" not in c.text]
    if after:
        assert any("<!--prev-formulas:1-->" in c.text for c in after)


def test_chunk_token_count_within_max(tk):
    md = "句子。" * 200
    segs = parse_segments(md)
    chunks = split_into_chunks(
        segs, tokenizer=tk, target_tokens=100, max_tokens=150, min_tokens=20,
    )
    for c in chunks:
        assert c.token_count <= 150
