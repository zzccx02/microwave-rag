from __future__ import annotations
from typing import Any

from microwave_rag.retrieval.hybrid import HybridRetriever
from microwave_rag.generation.context_builder import ContextBuilder
from microwave_rag.generation.answer_generator import AnswerGenerator
from microwave_rag.generation.citation import extract_citations
from microwave_rag.utils.logger import get_logger

log = get_logger("query_pipeline")


_NO_CONTEXT_MSG = "教材索引中未检索到与该问题相关的内容，无法回答。"


class QueryPipeline:
    def __init__(
        self,
        *,
        retriever: HybridRetriever,
        context_builder: ContextBuilder,
        generator: AnswerGenerator,
        chunks_by_id: dict[str, dict],
    ) -> None:
        self.retriever = retriever
        self.builder = context_builder
        self.generator = generator
        self.chunks_by_id = chunks_by_id

    def query(
        self,
        q: str,
        model_tag: str | None = None,
        enable_thinking: bool | None = None,
    ) -> dict[str, Any]:
        """Run the full retrieval+generation pipeline.

        Args:
          model_tag: optional ollama tag override (e.g., "qwen3:14b").
          enable_thinking: Qwen3 soft-switch. None=model default;
            True=/think; False=/no_think (fast direct answer).
            Ignored by models that don't honor the switch (DeepSeek-R1).
        """
        retrieved = self.retriever.search(q)
        log.info(
            "retrieved {} chunks for query: {!r} (model={}, think={})",
            len(retrieved), q[:60], model_tag or "default", enable_thinking,
        )

        if not retrieved:
            return {
                "answer": _NO_CONTEXT_MSG,
                "citations": [],
                "trace": {
                    "query": q, "retrieved_count": 0, "context_tokens": 0,
                    "retrieval_results": [], "model_tag": model_tag,
                    "enable_thinking": enable_thinking,
                },
            }

        ctx = self.builder.build(retrieved)
        gen = self.generator.generate(
            query=q,
            context_text=ctx["text"],
            model_tag=model_tag,
            enable_thinking=enable_thinking,
        )
        cites = extract_citations(gen["answer"], ctx["provenance"], self.chunks_by_id)

        return {
            "answer": gen["answer"],
            "citations": cites,
            "trace": {
                "query": q,
                "retrieved_count": len(retrieved),
                "context_tokens": ctx["tokens_used"],
                "model_tag": model_tag,
                "enable_thinking": enable_thinking,
                "retrieval_results": [
                    {"chunk_id": cid, "score": s, "section_path": p.get("section_path", [])}
                    for cid, s, p in retrieved
                ],
            },
        }
