# tests/test_api.py
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient
from app.api import build_app


def test_query_endpoint_returns_structured_response():
    pipeline = MagicMock()
    pipeline.query.return_value = {
        "answer": "答案 [chunk: c1]",
        "citations": [{
            "chunk_id": "c1",
            "section_path": ["第3章", "3.2"],
            "snippet": "原文片段",
        }],
        "trace": {"query": "q", "retrieved_count": 5, "context_tokens": 800, "retrieval_results": []},
    }
    app = build_app(pipeline=pipeline)
    client = TestClient(app)
    resp = client.post("/query", json={"query": "什么是特性阻抗"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "答案 [chunk: c1]"
    assert body["citations"][0]["chunk_id"] == "c1"
    assert body["trace"]["retrieved_count"] == 5
    pipeline.query.assert_called_once_with("什么是特性阻抗")


def test_healthz_endpoint():
    pipeline = MagicMock()
    app = build_app(pipeline=pipeline)
    client = TestClient(app)
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_query_validation_rejects_empty():
    pipeline = MagicMock()
    app = build_app(pipeline=pipeline)
    client = TestClient(app)
    resp = client.post("/query", json={"query": ""})
    assert resp.status_code == 422
