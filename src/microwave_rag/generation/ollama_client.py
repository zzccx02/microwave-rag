from __future__ import annotations
from typing import Any
import re
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*\Z", re.DOTALL)


def strip_think(text: str) -> str:
    """Remove <think>...</think> blocks emitted by DeepSeek-R1.

    - Removes well-formed <think>...</think> spans (greedy across newlines).
    - If output starts with an unclosed <think> (truncated reasoning), returns
      empty string — the model never emitted a real answer.
    """
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    return cleaned.strip()


class OllamaClient:
    def __init__(
        self,
        host: str,
        model_tag: str,
        timeout: float = 300.0,
        strip_reasoning: bool = True,
    ) -> None:
        self.host = host.rstrip("/")
        self.model_tag = model_tag
        self.timeout = timeout
        self.strip_reasoning = strip_reasoning

    def _build_payload(
        self,
        system: str,
        user: str,
        max_tokens: int,
        temperature: float,
        model_tag: str | None = None,
    ) -> dict[str, Any]:
        return {
            "model": model_tag or self.model_tag,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
            },
            "stream": False,
        }

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    def generate(
        self,
        system: str,
        user: str,
        max_tokens: int = 512,
        temperature: float = 0.1,
        model_tag: str | None = None,
    ) -> str:
        """Generate a response. If `model_tag` is given, override the default
        bound at construction (for runtime model selection without rebuilding
        the client).
        """
        payload = self._build_payload(system, user, max_tokens, temperature, model_tag)
        with httpx.Client(timeout=self.timeout) as c:
            r = c.post(f"{self.host}/api/chat", json=payload)
            r.raise_for_status()
            data = r.json()
        content = data["message"]["content"]
        # Always strip <think> for reasoning models. For non-reasoning models
        # the regex matches nothing so this is a no-op.
        return strip_think(content) if self.strip_reasoning else content
