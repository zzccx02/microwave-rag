from __future__ import annotations
import asyncio
from pathlib import Path
from typing import Any

import numpy as np

from lightrag import LightRAG
from lightrag.kg.shared_storage import initialize_pipeline_status
from lightrag.utils import EmbeddingFunc
from lightrag.prompt import PROMPTS

from microwave_rag.generation import OllamaClient
from microwave_rag.indexing.embedder_client import EmbedderClient
from microwave_rag.indexing.lightrag_zh_config import (
    ENTITY_TYPES_ZH,
    LANGUAGE,
    EXAMPLES_ZH,
    STRONG_CONSTRAINTS,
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
            # Append STRONG_CONSTRAINTS to whatever system prompt LightRAG provides.
            # Constraints forbid LLM-invented types (UNKNOWN/other), enforce
            # canonical formula naming (X.Y.Z), ban meta-words as entities,
            # and skip refs/authors/figures.
            base_system = system_prompt or "You are a knowledge graph specialist."
            full_system = f"{base_system}\n\n{STRONG_CONSTRAINTS}"
            # enable_thinking=False forces Qwen3 into /no_think mode so the LLM
            # doesn't waste output tokens on reasoning before emitting tuples.
            return self.llm_client.generate(
                system=full_system,
                user=prompt,
                max_tokens=kwargs.get("max_tokens", 2048),
                temperature=kwargs.get("temperature", 0.0),
                enable_thinking=False,
            )

        async def _embedding_func(texts: list[str]) -> np.ndarray:
            # LightRAG ≥1.4 nano_vector_db_impl reads `.size` off the result, so
            # we must return a numpy array rather than a plain list.
            out = self.embedder.embed(texts, return_dense=True, return_sparse=False)
            return np.array(out["dense"], dtype=np.float32)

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
        slow (~10-30s/chunk on deepseek-r1:14b).

        LightRAG ≥1.4 requires async initialization of storages and the shared
        pipeline status singleton before any insert. We do init + all inserts
        inside one event loop so the JSON storage backends share state.
        """
        return asyncio.run(self._ainsert_chunks(chunks))

    async def _ainsert_chunks(self, chunks: list[dict]) -> int:
        await self.rag.initialize_storages()
        await initialize_pipeline_status()
        n = 0
        for c in chunks:
            text = c["content"]
            section_path = " > ".join(c.get("section_path", []))
            if section_path:
                text = f"[{section_path}]\n{text}"
            await self.rag.ainsert(text)
            n += 1
            if n % 5 == 0:
                log.info("inserted {}/{} chunks into lightrag", n, len(chunks))
        return n
