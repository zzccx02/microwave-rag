# tests/test_answer_generator.py
from unittest.mock import MagicMock
from microwave_rag.generation.answer_generator import AnswerGenerator


def test_generate_returns_structured_dict():
    llm = MagicMock()
    llm.generate.return_value = "特性阻抗 $Z_0$ 由 L、C 决定 [chunk: c1]。"
    gen = AnswerGenerator(
        llm_client=llm,
        prompt_template="你是助手。{context}\n问题：{query}\n回答：",
        max_tokens=512,
    )
    out = gen.generate(
        query="什么是特性阻抗",
        context_text="### 第3章 3.2\n[chunk: c1]\n特性阻抗 Z0 = sqrt(L/C)",
    )
    assert "answer" in out
    assert "raw" in out
    assert out["answer"].strip() == "特性阻抗 $Z_0$ 由 L、C 决定 [chunk: c1]。"
    llm.generate.assert_called_once()


def test_prompt_template_substitution():
    llm = MagicMock()
    llm.generate.return_value = "ok"
    gen = AnswerGenerator(
        llm_client=llm,
        prompt_template="CTX={context}\nQ={query}",
        max_tokens=10,
    )
    gen.generate(query="QQ", context_text="CC")
    args, kwargs = llm.generate.call_args
    user = kwargs.get("user") or args[1]
    assert "CTX=CC" in user
    assert "Q=QQ" in user


def test_temperature_and_max_tokens_forwarded():
    llm = MagicMock()
    llm.generate.return_value = ""
    gen = AnswerGenerator(
        llm_client=llm, prompt_template="x{context}{query}", max_tokens=2048,
        temperature=0.3,
    )
    gen.generate(query="q", context_text="c")
    args, kwargs = llm.generate.call_args
    assert kwargs["max_tokens"] == 2048
    assert kwargs["temperature"] == 0.3
