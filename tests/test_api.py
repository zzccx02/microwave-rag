# tests/test_api.py
from unittest.mock import MagicMock
from fastapi.testclient import TestClient
from app.api import build_app


def _stub_pipeline_response():
    return {
        "answer": "答案 [chunk: c1]",
        "citations": [{
            "chunk_id": "c1",
            "section_path": ["第3章", "3.2"],
            "snippet": "原文片段",
            "content": "完整原文",
        }],
        "trace": {"query": "q", "retrieved_count": 5, "context_tokens": 800,
                  "retrieval_results": [], "model_tag": None},
    }


def test_query_endpoint_returns_structured_response():
    pipeline = MagicMock()
    pipeline.query.return_value = _stub_pipeline_response()
    app = build_app(pipeline=pipeline)
    client = TestClient(app)
    resp = client.post("/query", json={"query": "什么是特性阻抗"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "答案 [chunk: c1]"
    assert body["citations"][0]["chunk_id"] == "c1"
    assert body["trace"]["retrieved_count"] == 5
    # When the request omits both fields, pipeline is called with None for each.
    pipeline.query.assert_called_once_with(
        "什么是特性阻抗", model_tag=None, enable_thinking=None,
    )


def test_query_with_model_field_routes_to_pipeline():
    pipeline = MagicMock()
    pipeline.query.return_value = _stub_pipeline_response()
    app = build_app(pipeline=pipeline)
    client = TestClient(app)
    resp = client.post(
        "/query",
        json={"query": "什么是特性阻抗", "model": "qwen3:14b"},
    )
    assert resp.status_code == 200
    pipeline.query.assert_called_once_with(
        "什么是特性阻抗", model_tag="qwen3:14b", enable_thinking=None,
    )


def test_query_with_enable_thinking_routes_to_pipeline():
    """enable_thinking field forwarded to pipeline.query()."""
    pipeline = MagicMock()
    pipeline.query.return_value = _stub_pipeline_response()
    app = build_app(pipeline=pipeline)
    client = TestClient(app)
    resp = client.post(
        "/query",
        json={"query": "推导", "model": "qwen3:14b", "enable_thinking": True},
    )
    assert resp.status_code == 200
    pipeline.query.assert_called_once_with(
        "推导", model_tag="qwen3:14b", enable_thinking=True,
    )


def test_query_default_omits_enable_thinking():
    """When enable_thinking is not in the request body, pipeline gets None."""
    pipeline = MagicMock()
    pipeline.query.return_value = _stub_pipeline_response()
    app = build_app(pipeline=pipeline)
    client = TestClient(app)
    resp = client.post("/query", json={"query": "q"})
    assert resp.status_code == 200
    pipeline.query.assert_called_once_with(
        "q", model_tag=None, enable_thinking=None,
    )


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


def test_models_endpoint_returns_configured_options():
    pipeline = MagicMock()
    available = [
        {"tag": "deepseek-r1:14b", "label": "R1",
         "reasoning": True, "supports_thinking": False},
        {"tag": "qwen3:14b", "label": "Qwen3",
         "reasoning": False, "supports_thinking": True},
    ]
    app = build_app(
        pipeline=pipeline,
        available_models=available,
        default_model="deepseek-r1:14b",
    )
    client = TestClient(app)
    resp = client.get("/models")
    assert resp.status_code == 200
    body = resp.json()
    assert body["default"] == "deepseek-r1:14b"
    assert len(body["models"]) == 2
    tags = [m["tag"] for m in body["models"]]
    assert "deepseek-r1:14b" in tags
    assert "qwen3:14b" in tags
    r1 = next(m for m in body["models"] if m["tag"] == "deepseek-r1:14b")
    qwen = next(m for m in body["models"] if m["tag"] == "qwen3:14b")
    assert r1["is_default"] is True
    assert qwen["is_default"] is False
    # supports_thinking flag exposed correctly
    assert r1["supports_thinking"] is False
    assert qwen["supports_thinking"] is True


def test_models_endpoint_empty_when_not_configured():
    pipeline = MagicMock()
    app = build_app(pipeline=pipeline)
    client = TestClient(app)
    resp = client.get("/models")
    assert resp.status_code == 200
    body = resp.json()
    assert body["default"] == ""
    assert body["models"] == []
