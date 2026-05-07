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

    def query(self, q: str) -> dict[str, Any]:
        retrieved = self.retriever.search(q)
        log.info("retrieved {} chunks for query: {!r}", len(retrieved), q[:60])

        if not retrieved:
            return {
                "answer": _NO_CONTEXT_MSG,
                "citations": [],
                "trace": {
                    "query": q, "retrieved_count": 0, "context_tokens": 0,
                    "retrieval_results": [],
                },
            }

        ctx = self.builder.build(retrieved)
        gen = self.generator.generate(query=q, context_text=ctx["text"])
        cites = extract_citations(gen["answer"], ctx["provenance"], self.chunks_by_id)

        return {
            "answer": gen["answer"],
            "citations": cites,
            "trace": {
                "query": q,
                "retrieved_count": len(retrieved),
                "context_tokens": ctx["tokens_used"],
                "retrieval_results": [
                    {"chunk_id": cid, "score": s, "section_path": p.get("section_path", [])}
                    for cid, s, p in retrieved
                ],
            },
        }
