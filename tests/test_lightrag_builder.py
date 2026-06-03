# tests/test_lightrag_builder.py
from unittest.mock import patch, MagicMock, AsyncMock
from pathlib import Path
from microwave_rag.indexing.lightrag_builder import LightRAGBuilder
from microwave_rag.indexing.lightrag_zh_config import EXAMPLES_ZH


def test_examples_zh_format_safe_with_lightrag_delimiters():
    """LightRAG calls examples.format(**context) with tuple_delimiter and
    completion_delimiter. Any other literal braces in the template (e.g.
    LaTeX {L/C}) must be doubled, or str.format raises KeyError. Regression
    guard for the LaTeX-brace-as-format-placeholder bug."""
    ctx = {
        "tuple_delimiter": "<|#|>",
        "completion_delimiter": "<|COMPLETE|>",
    }
    for i, ex in enumerate(EXAMPLES_ZH):
        # If a literal `{foo}` slips into the template unescaped, this raises.
        rendered = ex.format(**ctx)
        assert "<|#|>" in rendered, f"EX{i+1}: tuple_delimiter not substituted"
        assert "<|COMPLETE|>" in rendered, f"EX{i+1}: completion_delimiter not substituted"


def test_builder_overrides_prompts_examples(tmp_path: Path):
    """The builder must replace lightrag.prompt.PROMPTS['entity_extraction_examples']
    with the Chinese physics few-shot examples from lightrag_zh_config."""
    with patch("microwave_rag.indexing.lightrag_builder.LightRAG") as mock_rag_cls:
        mock_rag_cls.return_value = MagicMock()
        from lightrag.prompt import PROMPTS
        original_examples = PROMPTS.get("entity_extraction_examples")
        try:
            LightRAGBuilder(
                working_dir=str(tmp_path / "storage"),
                llm_client=MagicMock(),
                embedder=MagicMock(),
            )
            assert PROMPTS["entity_extraction_examples"] != original_examples
            joined = "\n".join(PROMPTS["entity_extraction_examples"])
            assert "传输线" in joined or "特性阻抗" in joined
        finally:
            if original_examples is not None:
                PROMPTS["entity_extraction_examples"] = original_examples


def test_builder_passes_chinese_addon_params(tmp_path: Path):
    """LightRAG must be constructed with addon_params containing our Chinese
    entity types and language='Chinese'."""
    with patch("microwave_rag.indexing.lightrag_builder.LightRAG") as mock_rag_cls:
        mock_rag_cls.return_value = MagicMock()
        LightRAGBuilder(
            working_dir=str(tmp_path / "storage"),
            llm_client=MagicMock(),
            embedder=MagicMock(),
        )
        kwargs = mock_rag_cls.call_args.kwargs
        addon = kwargs.get("addon_params", {})
        assert "entity_types" in addon
        assert "物理量" in addon["entity_types"]
        assert "电路元件" in addon["entity_types"]
        assert addon.get("language") in {"Chinese", "中文"}


def test_insert_chunks_calls_rag_insert_per_chunk(tmp_path: Path):
    chunks = [
        {"id": "c1", "content": "传输线特性阻抗", "section_path": ["第3章", "3.2"]},
        {"id": "c2", "content": "驻波比", "section_path": ["第3章", "3.3"]},
    ]
    with patch("microwave_rag.indexing.lightrag_builder.LightRAG") as mock_rag_cls, \
         patch("microwave_rag.indexing.lightrag_builder.initialize_pipeline_status",
               new=AsyncMock()):
        mock_rag = MagicMock()
        mock_rag.ainsert = AsyncMock()
        mock_rag.initialize_storages = AsyncMock()
        mock_rag_cls.return_value = mock_rag

        builder = LightRAGBuilder(
            working_dir=str(tmp_path / "storage"),
            llm_client=MagicMock(),
            embedder=MagicMock(),
        )
        n = builder.insert_chunks(chunks)

    assert n == 2
    assert mock_rag.ainsert.await_count == 2
    mock_rag.initialize_storages.assert_awaited_once()
    # Section path is prepended to each insert
    inserted_texts = [call.args[0] for call in mock_rag.ainsert.await_args_list]
    assert any("第3章" in t for t in inserted_texts)


def test_embedding_func_wraps_embedder_client(tmp_path: Path):
    """The async embedding callback must call EmbedderClient.embed and return
    the dense vectors as a numpy array (LightRAG 1.4.16 reads `.size` off it)."""
    import numpy as np
    embedder = MagicMock()
    embedder.embed.return_value = {"dense": [[0.1, 0.2], [0.3, 0.4]]}

    with patch("microwave_rag.indexing.lightrag_builder.LightRAG") as mock_rag_cls:
        mock_rag_cls.return_value = MagicMock()
        builder = LightRAGBuilder(
            working_dir=str(tmp_path / "storage"),
            llm_client=MagicMock(),
            embedder=embedder,
        )
        emb_func_arg = mock_rag_cls.call_args.kwargs["embedding_func"]
        # In LightRAG 1.4.16 this is an EmbeddingFunc dataclass with a `.func`
        # attribute; on older versions it's a plain async callable.
        callable_func = getattr(emb_func_arg, "func", emb_func_arg)

        import asyncio
        result = asyncio.run(callable_func(["text1", "text2"]))

    assert isinstance(result, np.ndarray)
    np.testing.assert_array_equal(result, np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32))
    embedder.embed.assert_called_once()
