import pytest
from microwave_rag.utils.tokenizer import get_tokenizer, count_tokens


@pytest.mark.integration  # downloads HF tokenizer first time
def test_count_tokens_chinese(app_config):
    tk = get_tokenizer(app_config.tokenizer.hf_repo, app_config.tokenizer.cache_dir)
    n = count_tokens("传输线方程的解", tk)
    assert 3 <= n <= 12


def test_count_tokens_with_explicit_tokenizer():
    class FakeTok:
        def encode(self, s, add_special_tokens=False):
            return list(range(len(s)))
    n = count_tokens("hello", FakeTok())
    assert n == 5
