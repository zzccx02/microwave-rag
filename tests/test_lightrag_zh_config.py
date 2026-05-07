from microwave_rag.indexing.lightrag_zh_config import (
    ENTITY_TYPES_ZH,
    LANGUAGE,
    EXAMPLES_ZH,
)


def test_entity_types_are_chinese_physics_categories():
    expected = {"物理量", "电路元件", "公式编号", "数学符号", "物理现象", "方法", "单位"}
    assert expected.issubset(set(ENTITY_TYPES_ZH))


def test_language_is_chinese():
    assert LANGUAGE in {"Chinese", "中文"}


def test_examples_is_nonempty_list_of_strings():
    assert isinstance(EXAMPLES_ZH, list)
    assert len(EXAMPLES_ZH) >= 1
    assert all(isinstance(e, str) for e in EXAMPLES_ZH)


def test_examples_use_lightrag_delimiters():
    """Each example must contain the entity row + relation row + completion
    delimiter syntax that lightrag's parser expects."""
    for ex in EXAMPLES_ZH:
        assert "<|#|>" in ex or "{tuple_delimiter}" in ex
        assert "<|COMPLETE|>" in ex or "{completion_delimiter}" in ex
        assert "entity" in ex
        assert "relation" in ex


def test_examples_contain_chinese_physics_content():
    """At least one example must cite a real physics concept."""
    joined = "\n".join(EXAMPLES_ZH)
    assert any(term in joined for term in ["传输线", "特性阻抗", "驻波", "电磁", "波导", "谐振"])
