from __future__ import annotations
from typing import Protocol, Iterable
from microwave_rag.chunking.schema import FinalChild


class LLMLike(Protocol):
    def generate(
        self, system: str, user: str, max_tokens: int, temperature: float
    ) -> str: ...


SYSTEM = "你是一名严谨的中文教材索引助手。仅输出要求的摘要正文，不要任何前后缀。"


def _format_path(path: list[str]) -> str:
    return " > ".join(path)


def enrich_with_context(
    children: Iterable[FinalChild],
    *,
    llm: LLMLike,
    prompt_template: str,
    max_tokens: int = 120,
    temperature: float = 0.0,
) -> list[FinalChild]:
    out: list[FinalChild] = []
    for c in children:
        if c.context_summary:
            out.append(c)
            continue
        user = prompt_template.format(
            section_path=_format_path(c.section_path),
            content=c.content,
        )
        summary = llm.generate(
            system=SYSTEM, user=user, max_tokens=max_tokens, temperature=temperature
        ).strip()
        c.context_summary = summary
        out.append(c)
    return out
