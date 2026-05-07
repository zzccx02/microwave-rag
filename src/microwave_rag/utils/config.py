from __future__ import annotations
from pathlib import Path
from typing import Any
import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMOption(BaseModel):
    """One selectable model exposed via /models."""
    tag: str
    label: str
    reasoning: bool = False
    # Whether this model honors the `/think` `/no_think` soft-switch in the
    # user message tail. True for Qwen3-family; False for everything else.
    supports_thinking: bool = False


class LLMConfig(BaseModel):
    provider: str = "ollama"
    host: str = "http://localhost:11434"
    model_tag: str = "deepseek-r1:14b"
    available_models: list[LLMOption] = Field(default_factory=list)
    context_window: int = 8192
    temperature: float = 0.1
    num_predict: int = 1024


class EmbeddingConfig(BaseModel):
    url: str = "http://localhost:8001"
    dim: int = 1024
    model_name: str = "BAAI/bge-m3"


class RerankerConfig(BaseModel):
    url: str = "http://localhost:8002"
    model_name: str = "BAAI/bge-reranker-v2-m3"


class QdrantConfig(BaseModel):
    url: str = "http://localhost:6333"
    collection: str = "microwave_rag"
    dense_dim: int = 1024


class TokenizerConfig(BaseModel):
    hf_repo: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B"
    cache_dir: str = ".cache/tokenizers"


class PathsConfig(BaseModel):
    raw_dir: str = "data/raw"
    interim_dir: str = "data/interim"
    processed_dir: str = "data/processed"


class ChunkingConfig(BaseModel):
    target_tokens: int = 800
    min_tokens: int = 400
    max_tokens: int = 1500
    overlap_sentences: int = 1
    glue_phrases: list[str] = Field(default_factory=list)
    formula_atoms: dict[str, Any] = Field(default_factory=dict)
    context_summary: dict[str, int] = Field(default_factory=dict)


class IndexingConfig(BaseModel):
    bm25_path: str = "data/processed/bm25_index.pkl"
    lightrag_dir: str = "data/processed/lightrag_storage"


class RetrievalConfig(BaseModel):
    dense_top_k: int = 30
    sparse_top_k: int = 30
    graph_top_k: int = 20
    rrf_k: int = 60
    rrf_weights: dict[str, float] = Field(
        default_factory=lambda: {"dense": 1.0, "sparse": 0.8, "graph": 0.6}
    )
    rerank_top_n: int = 8
    rerank_pool: int = 50


class AppConfig(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm: LLMConfig = LLMConfig()
    embedding: EmbeddingConfig = EmbeddingConfig()
    reranker: RerankerConfig = RerankerConfig()
    qdrant: QdrantConfig = QdrantConfig()
    tokenizer: TokenizerConfig = TokenizerConfig()
    paths: PathsConfig = PathsConfig()
    chunking: ChunkingConfig = ChunkingConfig()
    indexing: IndexingConfig = IndexingConfig()
    retrieval: RetrievalConfig = RetrievalConfig()


def load_config(
    default_path: str | Path = "configs/default.yaml",
    chunking_path: str | Path = "configs/chunking.yaml",
) -> AppConfig:
    with open(default_path, "r", encoding="utf-8") as f:
        base: dict[str, Any] = yaml.safe_load(f) or {}
    with open(chunking_path, "r", encoding="utf-8") as f:
        base["chunking"] = yaml.safe_load(f) or {}
    return AppConfig(**base)
