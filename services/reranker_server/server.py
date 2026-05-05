from __future__ import annotations
import os
from fastapi import FastAPI
from pydantic import BaseModel
from FlagEmbedding import FlagReranker

MODEL_NAME = os.environ.get("MODEL_NAME", "BAAI/bge-reranker-v2-m3")
DEVICE = os.environ.get("DEVICE", "cpu")

app = FastAPI(title="bge-reranker server")
model: FlagReranker | None = None


class RerankRequest(BaseModel):
    query: str
    candidates: list[str]
    top_n: int | None = None


class RerankItem(BaseModel):
    index: int
    score: float


class RerankResponse(BaseModel):
    results: list[RerankItem]


@app.on_event("startup")
def load_model() -> None:
    global model
    use_fp16 = DEVICE.startswith("cuda")
    model = FlagReranker(MODEL_NAME, use_fp16=use_fp16, device=DEVICE)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok", "model": MODEL_NAME, "device": DEVICE}


@app.post("/rerank", response_model=RerankResponse)
def rerank(req: RerankRequest) -> RerankResponse:
    assert model is not None
    pairs = [(req.query, c) for c in req.candidates]
    scores = model.compute_score(pairs, normalize=True)
    if isinstance(scores, float):
        scores = [scores]
    items = [RerankItem(index=i, score=float(s)) for i, s in enumerate(scores)]
    items.sort(key=lambda x: x.score, reverse=True)
    if req.top_n is not None:
        items = items[: req.top_n]
    return RerankResponse(results=items)
