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
