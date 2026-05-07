# tests/test_reranker_client.py
from unittest.mock import patch, MagicMock
import pytest
from microwave_rag.retrieval.reranker_client import RerankerClient


def test_rerank_returns_ordered_results():
    fake_response = {
        "results": [
            {"index": 2, "score": 0.91},
            {"index": 0, "score": 0.55},
            {"index": 1, "score": 0.10},
        ]
    }
    with patch("httpx.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client_cls.return_value.__enter__.return_value = mock_client
        mock_response = MagicMock()
        mock_response.json.return_value = fake_response
        mock_response.raise_for_status = MagicMock()
        mock_client.post.return_value = mock_response

        client = RerankerClient(url="http://fake:8002")
        out = client.rerank("query", ["a", "b", "c"], top_n=2)

    assert out == [(2, 0.91), (0, 0.55)]
    mock_client.post.assert_called_once()
    args, kwargs = mock_client.post.call_args
    assert args[0].endswith("/rerank")
    assert kwargs["json"]["query"] == "query"
    assert kwargs["json"]["candidates"] == ["a", "b", "c"]
    assert kwargs["json"]["top_n"] == 2


def test_rerank_no_top_n_returns_all():
    fake_response = {"results": [{"index": 0, "score": 0.5}]}
    with patch("httpx.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client_cls.return_value.__enter__.return_value = mock_client
        mock_response = MagicMock()
        mock_response.json.return_value = fake_response
        mock_response.raise_for_status = MagicMock()
        mock_client.post.return_value = mock_response

        client = RerankerClient(url="http://fake:8002")
        out = client.rerank("q", ["a"])

    assert out == [(0, 0.5)]
    args, kwargs = mock_client.post.call_args
    assert "top_n" not in kwargs["json"] or kwargs["json"]["top_n"] is None


def test_url_trailing_slash_stripped():
    c = RerankerClient(url="http://x:8002/")
    assert c.url == "http://x:8002"


def test_healthz_returns_true_when_200():
    with patch("httpx.get") as mock_get:
        mock_get.return_value.status_code = 200
        c = RerankerClient(url="http://x:8002")
        assert c.healthz() is True


def test_healthz_returns_false_on_exception():
    with patch("httpx.get", side_effect=Exception("boom")):
        c = RerankerClient(url="http://x:8002")
        assert c.healthz() is False


@pytest.mark.integration
def test_rerank_against_live_service(app_config):
    c = RerankerClient(url=app_config.reranker.url)
    if not c.healthz():
        pytest.skip("reranker service not up")
    out = c.rerank(
        "传输线特性阻抗的定义",
        [
            "特性阻抗 Z0 = sqrt(L/C) 是传输线的固有参数",
            "驻波比描述电压的不均匀程度",
            "史密斯圆图是匹配设计工具",
        ],
        top_n=2,
    )
    assert len(out) == 2
    assert out[0][0] == 0  # first candidate (about 特性阻抗) should win
    assert out[0][1] > out[1][1]
