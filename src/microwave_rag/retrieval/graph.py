from __future__ import annotations
import re
from pathlib import Path

from lightrag import LightRAG, QueryParam
from lightrag.utils import EmbeddingFunc

from microwave_rag.generation.ollama_client import OllamaClient
from microwave_rag.indexing.embedder_client import EmbedderClient
from microwave_rag.utils.logger import get_logger

log = get_logger("graph_retriever")


# Match chunk ids that look like `child.<10hex>[.intro].<3-digit>` or
# `parent.<10hex>[.intro]` so we can pull them out of LightRAG's free-form
# context text.
_CHUNK_ID_RE = re.compile(r"\b((?:child|parent)\.[a-z0-9]+(?:\.intro)?(?:\.\d{3})?)\b")


class GraphRetriever:
    """Wraps LightRAG hybrid (dual-level) query.

    Returns chunk-level results: LightRAG produces a context string mixing
    entity descriptions, relation summaries, and chunk excerpts; we extract
    chunk_ids that appear in that string and filter them through `chunks_by_id`.

    Score is a positional rank-based score (1.0, 0.99, ...) — LightRAG doesn't
    return per-chunk relevance scores in `only_need_context=True` mode, so we
    impute ranks. RRF fusion later normalizes anyway.
    """

    def __init__(
        self,
        *,
        working_dir: str,
        llm_client: OllamaClient,
        embedder: EmbedderClient,
        chunks_by_id: dict[str, dict] | None = None,
        embedding_dim: int = 1024,
        max_token_size: int = 8192,
    ) -> None:
        self.working_dir = Path(working_dir)
        self.chunks_by_id = chunks_by_id or {}
        self.rag: LightRAG | None = None

        if not self.working_dir.exists():
            log.warning(
                "lightrag working_dir {} does not exist; GraphRetriever will return []",
                self.working_dir,
            )
            return

        # Replicate the wiring from LightRAGBuilder so the loaded graph can be queried.
        async def _llm_func(prompt, system_prompt=None, history_messages=None, **kw):
            return llm_client.generate(
                system=system_prompt or "You are a helpful assistant.",
                user=prompt,
                max_tokens=kw.get("max_tokens", 2048),
                temperature=kw.get("temperature", 0.0),
            )

        async def _embedding_func(texts):
            out = embedder.embed(texts, return_dense=True, return_sparse=False)
            return out["dense"]

        self.rag = LightRAG(
            working_dir=str(self.working_dir),
            llm_model_func=_llm_func,
            embedding_func=EmbeddingFunc(
                embedding_dim=embedding_dim,
                max_token_size=max_token_size,
                func=_embedding_func,
            ),
        )

    def search(self, query: str, top_k: int = 20) -> list[tuple[str, float, dict]]:
        if self.rag is None:
            return []
        try:
            ctx_text = self.rag.query(
                query,
                param=QueryParam(mode="hybrid", only_need_context=True, top_k=top_k),
            )
        except Exception as e:
            log.error("LightRAG query failed: {}", e)
            return []
        if not isinstance(ctx_text, str):
            ctx_text = str(ctx_text)

        seen: list[str] = []
        for m in _CHUNK_ID_RE.finditer(ctx_text):
            cid = m.group(1)
            if cid in self.chunks_by_id and cid not in seen:
                seen.append(cid)
            if len(seen) >= top_k:
                break

        n = len(seen)
        return [
            (cid, 1.0 - (i / max(n, 1)) * 0.5, self.chunks_by_id[cid])
            for i, cid in enumerate(seen)
        ]
