from __future__ import annotations
import uuid
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    SparseIndexParams,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from microwave_rag.indexing.embedder_client import EmbedderClient


_NAMESPACE = uuid.UUID("12345678-1234-5678-1234-567812345678")


def chunk_id_to_uuid(chunk_id: str) -> str:
    """Map a string chunk id (e.g. 'child.abc123.000') to a stable UUID."""
    return str(uuid.uuid5(_NAMESPACE, chunk_id))


class QdrantStore:
    def __init__(self, url: str, collection: str, dense_dim: int = 1024) -> None:
        self.client = QdrantClient(url=url)
        self.collection = collection
        self.dense_dim = dense_dim

    def ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            return
        self.client.create_collection(
            self.collection,
            vectors_config={
                "dense": VectorParams(size=self.dense_dim, distance=Distance.COSINE)
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(index=SparseIndexParams())
            },
        )

    def upsert_chunks(
        self,
        chunks: list[dict],
        *,
        embedder: EmbedderClient,
        batch_size: int = 16,
    ) -> int:
        n = 0
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            texts = [
                (c.get("context_summary") or "") + "\n" + c["content"]
                for c in batch
            ]
            out = embedder.embed(texts, return_dense=True, return_sparse=True)
            points: list[PointStruct] = []
            for j, c in enumerate(batch):
                sparse_dict = out["sparse"][j]
                indices = [int(k) for k in sparse_dict.keys()]
                values = [float(v) for v in sparse_dict.values()]
                points.append(
                    PointStruct(
                        id=chunk_id_to_uuid(c["id"]),
                        payload=c,
                        vector={
                            "dense": out["dense"][j],
                            "sparse": SparseVector(indices=indices, values=values),
                        },
                    )
                )
            self.client.upsert(self.collection, points=points)
            n += len(points)
        return n
