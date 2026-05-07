# tests/test_embedder_client.py
from unittest.mock import patch, MagicMock
import pytest
from microwave_rag.indexing.embedder_client import EmbedderClient


def test_embed_returns_dense_and_sparse():
    fake_response = {
        "dense": [[0.1, 0.2, 0.3]],
        "sparse": [{"123": 0.5, "456": 0.3}],
    }
    with patch("httpx.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client_cls.return_value.__enter__.return_value = mock_client
        mock_response = MagicMock()
        mock_response.json.return_value = fake_response
        mock_response.raise_for_status = MagicMock()
        mock_client.post.return_value = mock_response

        client = EmbedderClient(url="http://fake:8001")
        out = client.embed(["text"])

    assert out == fake_response
    # Verify we POST'd to /embed with right body
    mock_client.post.assert_called_once()
    args, kwargs = mock_client.post.call_args
    assert args[0].endswith("/embed")
    assert kwargs["json"]["texts"] == ["text"]
    assert kwargs["json"]["return_dense"] is True
    assert kwargs["json"]["return_sparse"] is True


def test_url_trailing_slash_stripped():
    client = EmbedderClient(url="http://x:8001/")
    assert client.url == "http://x:8001"


def test_healthz_returns_false_on_error():
    with patch("httpx.get", side_effect=Exception("boom")):
        client = EmbedderClient(url="http://nowhere")
        assert client.healthz() is False


@pytest.mark.integration
def test_embed_against_live_service(app_config):
    """Live service must be running on app_config.embedding.url."""
    client = EmbedderClient(url=app_config.embedding.url)
    assert client.healthz()
    out = client.embed(["微波"])
    assert "dense" in out and "sparse" in out
    assert len(out["dense"]) == 1
    assert len(out["dense"][0]) == app_config.embedding.dim
