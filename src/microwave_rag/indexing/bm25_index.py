from __future__ import annotations
import pickle
from pathlib import Path

import jieba
import regex as re
from rank_bm25 import BM25Okapi


_FORMULA_RE = re.compile(r"\$\$.+?\$\$|\$[^$\n]+\$", re.DOTALL)


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize Chinese text with formulas preserved as single tokens.

    Formula spans (`$$..$$` and `$..$`) are extracted whole; surrounding
    text is jieba-tokenized.
    """
    parts: list[str] = []
    cursor = 0
    for m in _FORMULA_RE.finditer(text):
        if m.start() > cursor:
            parts.extend(jieba.cut(text[cursor:m.start()]))
        parts.append(m.group(0))
        cursor = m.end()
    if cursor < len(text):
        parts.extend(jieba.cut(text[cursor:]))
    return [t for t in parts if t.strip()]


class BM25Index:
    def __init__(
        self,
        chunks: list[dict] | None = None,
        *,
        model: BM25Okapi | None = None,
        chunk_ids: list[str] | None = None,
    ) -> None:
        if model is not None and chunk_ids is not None:
            self.model = model
            self.chunk_ids = chunk_ids
            return
        if not chunks:
            raise ValueError("BM25Index requires non-empty chunks list")
        tokens = [tokenize_for_bm25(c["content"]) for c in chunks]
        self.model = BM25Okapi(tokens)
        self.chunk_ids = [c["id"] for c in chunks]

    def search(self, query: str, top_k: int = 30) -> list[tuple[str, float]]:
        q_tokens = tokenize_for_bm25(query)
        scores = self.model.get_scores(q_tokens)
        ranked = sorted(
            zip(self.chunk_ids, scores), key=lambda x: x[1], reverse=True
        )
        return ranked[:top_k]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "chunk_ids": self.chunk_ids}, f)

    @classmethod
    def load(cls, path: str | Path) -> "BM25Index":
        with open(path, "rb") as f:
            data = pickle.load(f)
        return cls(model=data["model"], chunk_ids=data["chunk_ids"])
