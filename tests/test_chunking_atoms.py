import json
from pathlib import Path
import pytest
from microwave_rag.chunking import parse_segments, split_into_chunks


class FakeTok:
    def encode(self, s, add_special_tokens=False):
        return list(range(len(s)))


GLUE = [
    "代入", "将式", "由此可得", "由此可知", "因此", "所以",
    "化简得", "整理得", "整理后", "不难看出", "同理", "类似地",
    "注意到", "观察到", "综上", "由式", "代入上式", "可得",
    "其中", "则",
]


@pytest.fixture(scope="module")
def samples(fixtures_dir: Path):
    return json.loads((fixtures_dir / "unbreakable_samples.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name,sample_idx", [
    pytest.param("placeholder", i, id=f"sample_{i}") for i in range(20)
])
def test_must_be_together_in_one_chunk(name, sample_idx, samples):
    sample = samples[sample_idx]
    segs = parse_segments(sample["md"])
    chunks = split_into_chunks(
        segs,
        tokenizer=FakeTok(),
        target_tokens=60,   # tight target to force splits where allowed
        max_tokens=400,
        min_tokens=10,
        glue_phrases=GLUE,
    )
    # Some chunk must contain ALL must_be_together substrings
    found = False
    for c in chunks:
        if all(s in c.text for s in sample["must_be_together"]):
            found = True
            break
    assert found, (
        f"Sample {sample['name']!r} broken across chunks. "
        f"Required: {sample['must_be_together']}. "
        f"Got chunks: {[c.text[:60] for c in chunks]}"
    )
