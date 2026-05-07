from __future__ import annotations
from typing import Any
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential


class RerankerClient:
    def __init__(self, url: str, timeout: float = 60.0) -> None:
        self.url = url.rstrip("/")
        self.timeout = timeout

    def healthz(self) -> bool:
        try:
            r = httpx.get(f"{self.url}/healthz", timeout=5.0)
            return r.status_code == 200
        except Exception:
            return False

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    def rerank(
        self,
        query: str,
        candidates: list[str],
        top_n: int | None = None,
    ) -> list[tuple[int, float]]:
        payload: dict[str, Any] = {"query": query, "candidates": candidates}
        if top_n is not None:
            payload["top_n"] = top_n
        with httpx.Client(timeout=self.timeout) as c:
            r = c.post(f"{self.url}/rerank", json=payload)
            r.raise_for_status()
            data = r.json()
        results = [(item["index"], item["score"]) for item in data["results"]]
        if top_n is not None:
            results = results[:top_n]
        return results
