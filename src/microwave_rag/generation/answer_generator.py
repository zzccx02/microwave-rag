from __future__ import annotations
from typing import Protocol


class LLMLike(Protocol):
    def generate(
        self, system: str, user: str, max_tokens: int, temperature: float
    ) -> str: ...


SYSTEM_PROMPT = "你是一名严谨的中文教材问答助手。仅基于参考资料回答。"


class AnswerGenerator:
    def __init__(
        self,
        *,
        llm_client: LLMLike,
        prompt_template: str,
        max_tokens: int = 1024,
        temperature: float = 0.1,
    ) -> None:
        self.llm = llm_client
        self.prompt_template = prompt_template
        self.max_tokens = max_tokens
        self.temperature = temperature

    def generate(self, *, query: str, context_text: str) -> dict:
        user = self.prompt_template.format(context=context_text, query=query)
        raw = self.llm.generate(
            system=SYSTEM_PROMPT,
            user=user,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        return {
            "answer": raw.strip(),
            "raw": raw,
        }
