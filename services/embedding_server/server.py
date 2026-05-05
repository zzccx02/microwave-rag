from __future__ import annotations
import os
from typing import Literal
from fastapi import FastAPI
from pydantic import BaseModel
from FlagEmbedding import BGEM3FlagModel

MODEL_NAME = os.environ.get("MODEL_NAME", "BAAI/bge-m3")
DEVICE = os.environ.get("DEVICE", "cpu")

app = FastAPI(title="bge-m3 embedding server")
model: BGEM3FlagModel | None = None


class EmbedRequest(BaseModel):
    texts: list[str]
    return_dense: bool = True
    return_sparse: bool = True
    return_colbert: bool = False
    max_length: int = 8192


class EmbedResponse(BaseModel):
    dense: list[list[float]] | None = None
    sparse: list[dict[str, float]] | None = None
    colbert: list[list[list[float]]] | None = None


@app.on_event("startup")
def load_model() -> None:
    global model
    use_fp16 = DEVICE.startswith("cuda")
    model = BGEM3FlagModel(MODEL_NAME, use_fp16=use_fp16, device=DEVICE)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok", "model": MODEL_NAME, "device": DEVICE}


@app.post("/embed", response_model=EmbedResponse)
def embed(req: EmbedRequest) -> EmbedResponse:
    assert model is not None
    out = model.encode(
        req.texts,
        return_dense=req.return_dense,
        return_sparse=req.return_sparse,
        return_colbert_vecs=req.return_colbert,
        max_length=req.max_length,
    )
    resp = EmbedResponse()
    if req.return_dense:
        resp.dense = [v.tolist() for v in out["dense_vecs"]]
    if req.return_sparse:
        resp.sparse = [
            {str(k): float(v) for k, v in lex.items()}
            for lex in out["lexical_weights"]
        ]
    if req.return_colbert:
        resp.colbert = [m.tolist() for m in out["colbert_vecs"]]
    return resp
