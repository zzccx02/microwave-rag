from __future__ import annotations
from typing import Any
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential


class EmbedderClient:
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
    def embed(
        self,
        texts: list[str],
        return_dense: bool = True,
        return_sparse: bool = True,
        max_length: int = 8192,
    ) -> dict[str, Any]:
        payload = {
            "texts": texts,
            "return_dense": return_dense,
            "return_sparse": return_sparse,
            "max_length": max_length,
        }
        with httpx.Client(timeout=self.timeout) as c:
            r = c.post(f"{self.url}/embed", json=payload)
            r.raise_for_status()
            return r.json()
