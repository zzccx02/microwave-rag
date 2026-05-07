from __future__ import annotations
from pathlib import Path
from typing import Any

from lightrag import LightRAG
from lightrag.utils import EmbeddingFunc
from lightrag.prompt import PROMPTS

from microwave_rag.generation import OllamaClient
from microwave_rag.indexing.embedder_client import EmbedderClient
from microwave_rag.indexing.lightrag_zh_config import (
    ENTITY_TYPES_ZH,
    LANGUAGE,
    EXAMPLES_ZH,
)
from microwave_rag.utils.logger import get_logger

log = get_logger("lightrag_builder")


class LightRAGBuilder:
    """Wraps LightRAG with our Ollama LLM, bge-m3 embedder, and Chinese-physics
    customization (entity types + few-shot examples)."""

    def __init__(
        self,
        *,
        working_dir: str,
        llm_client: OllamaClient,
        embedder: EmbedderClient,
        embedding_dim: int = 1024,
        max_token_size: int = 8192,
    ) -> None:
        self.llm_client = llm_client
        self.embedder = embedder

        # Replace LightRAG's default English few-shot examples with our
        # Chinese physics ones. This is a global mutation of the lightrag
        # PROMPTS dict — acceptable because we control the LightRAG
        # instance lifecycle and don't run multiple builders concurrently
        # against different domains.
        PROMPTS["entity_extraction_examples"] = EXAMPLES_ZH

        Path(working_dir).mkdir(parents=True, exist_ok=True)

        async def _llm_func(
            prompt: str,
            system_prompt: str | None = None,
            history_messages: list[dict] | None = None,
            **kwargs: Any,
        ) -> str:
            # LightRAG passes the full system+user prompt; OllamaClient already
            # strips <think>...</think> via strip_reasoning=True (default).
            return self.llm_client.generate(
                system=system_prompt or "You are a knowledge graph specialist.",
                user=prompt,
                max_tokens=kwargs.get("max_tokens", 2048),
                temperature=kwargs.get("temperature", 0.0),
            )

        async def _embedding_func(texts: list[str]) -> list[list[float]]:
            out = self.embedder.embed(texts, return_dense=True, return_sparse=False)
            return out["dense"]

        embedding_func = EmbeddingFunc(
            embedding_dim=embedding_dim,
            max_token_size=max_token_size,
            func=_embedding_func,
        )

        self.rag = LightRAG(
            working_dir=str(working_dir),
            llm_model_func=_llm_func,
            embedding_func=embedding_func,
            addon_params={
                "entity_types": ENTITY_TYPES_ZH,
                "language": LANGUAGE,
            },
        )

    def insert_chunks(self, chunks: list[dict]) -> int:
        """Insert each chunk's content (with section path prefix) into LightRAG.
        Each insert triggers entity+relation extraction via the LLM, so this is
        slow (~10-30s/chunk on deepseek-r1:14b)."""
        n = 0
        for c in chunks:
            text = c["content"]
            section_path = " > ".join(c.get("section_path", []))
            if section_path:
                text = f"[{section_path}]\n{text}"
            self.rag.insert(text)
            n += 1
            if n % 5 == 0:
                log.info("inserted {}/{} chunks into lightrag", n, len(chunks))
        return n
