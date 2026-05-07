import pytest
from microwave_rag.generation.ollama_client import OllamaClient, strip_think


@pytest.mark.integration
def test_ollama_generate_returns_chinese(app_config):
    client = OllamaClient(
        host=app_config.llm.host,
        model_tag=app_config.llm.model_tag,
    )
    out = client.generate(
        system="你是助手。直接用一句话回答，不要思考过程。",
        user="请用一句话回答：什么是特性阻抗？",
        max_tokens=200,
        temperature=0.0,
    )
    assert out.strip()
    # Returned content must NOT contain raw <think> tags after stripping
    assert "<think>" not in out and "</think>" not in out
    assert any("一" <= ch <= "鿿" for ch in out)


def test_ollama_client_constructs_payload():
    client = OllamaClient(host="http://x", model_tag="t")
    payload = client._build_payload("sys", "user", max_tokens=10, temperature=0.5)
    assert payload["model"] == "t"
    assert payload["options"]["num_predict"] == 10
    assert payload["options"]["temperature"] == 0.5
    assert payload["messages"][0]["role"] == "system"
    assert payload["messages"][1]["role"] == "user"
    assert payload["stream"] is False


def test_strip_think_removes_block():
    raw = "<think>let me think...\nstep 1\n</think>\n\n答案是42。"
    assert strip_think(raw) == "答案是42。"


def test_strip_think_removes_unclosed_leading_block():
    # R1 sometimes outputs <think> without closing if num_predict is small
    raw = "<think>partial reasoning that got truncated"
    assert strip_think(raw) == ""


def test_strip_think_passthrough_when_no_block():
    raw = "纯净答案，无 think 段。"
    assert strip_think(raw) == raw


def test_strip_think_handles_multiple_blocks():
    raw = "<think>a</think>part1<think>b</think>part2"
    assert strip_think(raw) == "part1part2"


# ===== Qwen3 thinking soft-switch tests =====

from unittest.mock import patch, MagicMock


def _mock_ollama_response(content: str = "ok"):
    mock_response = MagicMock()
    mock_response.json.return_value = {"message": {"content": content}}
    mock_response.raise_for_status = MagicMock()
    return mock_response


def test_generate_no_think_appends_softswitch():
    """enable_thinking=False -> user message ends with '/no_think'."""
    client = OllamaClient(host="http://x", model_tag="qwen3:14b")
    with patch("httpx.Client") as mock_client_cls:
        mc = MagicMock()
        mock_client_cls.return_value.__enter__.return_value = mc
        mc.post.return_value = _mock_ollama_response("ans")
        client.generate(
            system="sys", user="问题",
            max_tokens=10, temperature=0.0,
            enable_thinking=False,
        )
    sent = mc.post.call_args.kwargs["json"]
    user_msg = sent["messages"][1]["content"]
    assert user_msg.endswith("/no_think")
    assert "问题" in user_msg


def test_generate_think_appends_softswitch():
    """enable_thinking=True -> user message ends with '/think'."""
    client = OllamaClient(host="http://x", model_tag="qwen3:14b")
    with patch("httpx.Client") as mock_client_cls:
        mc = MagicMock()
        mock_client_cls.return_value.__enter__.return_value = mc
        mc.post.return_value = _mock_ollama_response("ans")
        client.generate(
            system="sys", user="复杂推导",
            max_tokens=10, temperature=0.0,
            enable_thinking=True,
        )
    sent = mc.post.call_args.kwargs["json"]
    user_msg = sent["messages"][1]["content"]
    assert user_msg.endswith("/think")
    assert "复杂推导" in user_msg
    # Specifically: must NOT contain /no_think
    assert "/no_think" not in user_msg


def test_generate_none_thinking_passes_user_unchanged():
    """enable_thinking=None -> user message unchanged (model uses default)."""
    client = OllamaClient(host="http://x", model_tag="deepseek-r1:14b")
    with patch("httpx.Client") as mock_client_cls:
        mc = MagicMock()
        mock_client_cls.return_value.__enter__.return_value = mc
        mc.post.return_value = _mock_ollama_response("ans")
        client.generate(
            system="sys", user="q",
            max_tokens=10, temperature=0.0,
            enable_thinking=None,
        )
    sent = mc.post.call_args.kwargs["json"]
    user_msg = sent["messages"][1]["content"]
    assert user_msg == "q"
