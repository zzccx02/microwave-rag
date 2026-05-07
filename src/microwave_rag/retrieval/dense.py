from __future__ import annotations
from qdrant_client import QdrantClient

from microwave_rag.indexing.embedder_client import EmbedderClient


class DenseRetriever:
    def __init__(
        self,
        *,
        qdrant_client: QdrantClient,
        embedder: EmbedderClient,
        collection: str,
        dense_dim: int = 1024,
    ) -> None:
        self.client = qdrant_client
        self.embedder = embedder
        self.collection = collection
        self.dense_dim = dense_dim

    def search(self, query: str, top_k: int = 30) -> list[tuple[str, float, dict]]:
        out = self.embedder.embed([query], return_dense=True, return_sparse=False)
        dense_vec = out["dense"][0]
        # qdrant-client 1.13+ replaces search() with query_points()
        result = self.client.query_points(
            collection_name=self.collection,
            query=dense_vec,
            using="dense",
            limit=top_k,
            with_payload=True,
        )
        return [(h.payload["id"], float(h.score), h.payload) for h in result.points]
