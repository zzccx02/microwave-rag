from __future__ import annotations
from typing import Any
from qdrant_client import QdrantClient
from qdrant_client.models import SparseVector

from microwave_rag.indexing.embedder_client import EmbedderClient
from microwave_rag.indexing.bm25_index import BM25Index


class SparseRetriever:
    """Hybrid sparse retriever: Qdrant sparse vector OR BM25, merged by max score
    per chunk_id.

    `chunks_by_id` maps chunk_id -> chunk dict; required to enrich BM25 hits with
    payload data (BM25 only knows ids and scores).
    """

    def __init__(
        self,
        *,
        qdrant_client: QdrantClient,
        embedder: EmbedderClient,
        collection: str,
        bm25_index: BM25Index | None = None,
        chunks_by_id: dict[str, dict] | None = None,
    ) -> None:
        self.client = qdrant_client
        self.embedder = embedder
        self.collection = collection
        self.bm25 = bm25_index
        self.chunks_by_id = chunks_by_id or {}

    def search(self, query: str, top_k: int = 30) -> list[tuple[str, float, dict]]:
        merged: dict[str, tuple[float, dict]] = {}

        # Path A: Qdrant sparse
        out = self.embedder.embed([query], return_dense=False, return_sparse=True)
        sparse_dict = out["sparse"][0]
        if sparse_dict:
            sv = SparseVector(
                indices=[int(k) for k in sparse_dict.keys()],
                values=[float(v) for v in sparse_dict.values()],
            )
            # qdrant-client 1.13+ replaces search() with query_points()
            result = self.client.query_points(
                collection_name=self.collection,
                query=sv,
                using="sparse",
                limit=top_k,
                with_payload=True,
            )
            for h in result.points:
                cid = h.payload["id"]
                score = float(h.score)
                if cid not in merged or score > merged[cid][0]:
                    merged[cid] = (score, h.payload)

        # Path B: BM25
        if self.bm25 is not None:
            for cid, score in self.bm25.search(query, top_k=top_k):
                payload = self.chunks_by_id.get(cid) or {"id": cid}
                if cid not in merged or score > merged[cid][0]:
                    merged[cid] = (float(score), payload)

        items = [(cid, s, p) for cid, (s, p) in merged.items()]
        items.sort(key=lambda x: x[1], reverse=True)
        return items[:top_k]
