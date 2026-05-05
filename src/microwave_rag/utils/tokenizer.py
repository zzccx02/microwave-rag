from __future__ import annotations
from functools import lru_cache
from pathlib import Path
from typing import Protocol


class TokenizerLike(Protocol):
    def encode(self, s: str, add_special_tokens: bool = False) -> list[int]: ...


@lru_cache(maxsize=4)
def get_tokenizer(hf_repo: str, cache_dir: str | None = None) -> TokenizerLike:
    from transformers import AutoTokenizer
    kwargs: dict = {"trust_remote_code": True}
    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        kwargs["cache_dir"] = cache_dir
    return AutoTokenizer.from_pretrained(hf_repo, **kwargs)


def count_tokens(text: str, tokenizer: TokenizerLike) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))
