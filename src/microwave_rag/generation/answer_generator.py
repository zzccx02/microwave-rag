from __future__ import annotations
from typing import Protocol


class LLMLike(Protocol):
    def generate(
        self,
        system: str,
        user: str,
        max_tokens: int,
        temperature: float,
        model_tag: str | None = None,
        enable_thinking: bool | None = None,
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

    def generate(
        self,
        *,
        query: str,
        context_text: str,
        model_tag: str | None = None,
        enable_thinking: bool | None = None,
    ) -> dict:
        """Args:
          model_tag: optional ollama tag override (runtime model selection).
          enable_thinking: optional thinking-mode soft-switch for Qwen3.
            None means model uses its default; True forces /think; False forces
            /no_think for fast direct answers.
        """
        user = self.prompt_template.format(context=context_text, query=query)
        raw = self.llm.generate(
            system=SYSTEM_PROMPT,
            user=user,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            model_tag=model_tag,
            enable_thinking=enable_thinking,
        )
        return {
            "answer": raw.strip(),
            "raw": raw,
            "model_tag_used": model_tag,
            "thinking_used": enable_thinking,
        }
