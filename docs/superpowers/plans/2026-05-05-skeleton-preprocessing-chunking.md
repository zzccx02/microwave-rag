# 项目骨架 + 数据预处理 + 公式感知切块 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 mathpix 输出的 raw markdown（先用教材 1 章作为 fixture）端到端跑成 `data/processed/chunks.jsonl`，并附 `parents.jsonl` + `formula_index.json`，所有公式与推导链完整保留。

**Architecture:** 三层流水线 — 预处理（清洗/标准化/章节树）→ 切块（公式感知两遍切分 + parent/child + contextual 增强 + 公式反向索引）→ 持久化。基础设施层并行起 Qdrant、bge-m3 embedding 服务、bge-reranker 服务、Ollama（DeepSeek-R1-14B），但本计划只验证服务可达，不入库（入库在下一份计划）。

**Tech Stack:** Python 3.11、pydantic-settings、loguru、pytest、FastAPI、FlagEmbedding、transformers（Qwen2.5 tokenizer，R1-14B 蒸馏底模）、jieba、ollama、Qdrant、Docker Compose。

**对齐的 spec：** `docs/specs/2026-05-05-microwave-rag-design.md`（v1.1）。

---

## 文件结构

本计划完成后应得到：

```
microwave-rag/
├── pyproject.toml                                 # T1
├── .gitignore                                     # T1
├── .env.example                                   # T1
├── docker-compose.yml                             # T3
├── configs/
│   ├── default.yaml                               # T2
│   ├── chunking.yaml                              # T2
│   └── prompts/
│       └── chunk_context.txt                      # T14
├── data/
│   ├── raw/.gitkeep                               # T1
│   ├── interim/.gitkeep                           # T1
│   └── processed/.gitkeep                         # T1
├── services/
│   ├── embedding_server/
│   │   ├── server.py                              # T4
│   │   ├── Dockerfile                             # T4
│   │   └── requirements.txt                       # T4
│   └── reranker_server/
│       ├── server.py                              # T5
│       ├── Dockerfile                             # T5
│       └── requirements.txt                       # T5
├── src/microwave_rag/
│   ├── __init__.py
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── config.py                              # T2
│   │   ├── logger.py                              # T2
│   │   └── tokenizer.py                           # T7
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── md_cleaner.py                          # T8
│   │   ├── formula_normalizer.py                  # T9
│   │   └── structure_parser.py                    # T10
│   ├── chunking/
│   │   ├── __init__.py
│   │   ├── segments.py                            # T11
│   │   ├── splitter.py                            # T12
│   │   ├── enricher.py                            # T14
│   │   └── formula_indexer.py                     # T15
│   ├── generation/
│   │   ├── __init__.py
│   │   └── ollama_client.py                       # T6
│   └── pipeline/
│       ├── __init__.py
│       └── ingest.py                              # T16
├── scripts/
│   └── run_ingest.py                              # T16
└── tests/
    ├── __init__.py
    ├── conftest.py                                # T2
    ├── fixtures/
    │   ├── tiny_chapter_raw.md                    # T8
    │   ├── tiny_chapter_clean.md                  # T9
    │   ├── tiny_chapter_normalized.md             # T10
    │   └── unbreakable_samples.json               # T17
    ├── test_md_cleaner.py                         # T8
    ├── test_formula_normalizer.py                 # T9
    ├── test_structure_parser.py                   # T10
    ├── test_segments.py                           # T11
    ├── test_splitter.py                           # T12
    ├── test_enricher.py                           # T14
    ├── test_formula_indexer.py                    # T15
    ├── test_chunking_atoms.py                     # T17
    └── test_ingest_smoke.py                       # T18
```

---

## Task 1: 项目骨架

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `.env.example`
- Create: `data/raw/.gitkeep`, `data/interim/.gitkeep`, `data/processed/.gitkeep`
- Create: `src/microwave_rag/__init__.py`, `tests/__init__.py`

- [ ] **Step 1: Write `pyproject.toml`**

```toml
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "microwave-rag"
version = "0.1.0"
description = "Local RAG over a Chinese microwave electronics textbook"
requires-python = ">=3.11"
dependencies = [
    "pydantic>=2.6",
    "pydantic-settings>=2.2",
    "pyyaml>=6.0",
    "loguru>=0.7",
    "transformers>=4.40",
    "tokenizers>=0.19",
    "jieba>=0.42",
    "regex>=2024.4",
    "markdown-it-py>=3.0",
    "httpx>=0.27",
    "ollama>=0.2",
    "tenacity>=8.2",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0",
    "pytest-asyncio>=0.23",
    "ruff>=0.4",
    "mypy>=1.10",
]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-v"

[tool.ruff]
line-length = 100
target-version = "py311"
```

- [ ] **Step 2: Write `.gitignore`**

```
__pycache__/
*.pyc
.pytest_cache/
.ruff_cache/
.mypy_cache/
.venv/
venv/
*.egg-info/
dist/
build/
.env
data/raw/*
!data/raw/.gitkeep
data/interim/*
!data/interim/.gitkeep
data/processed/*
!data/processed/.gitkeep
qdrant_storage/
```

- [ ] **Step 3: Write `.env.example`**

```
OLLAMA_HOST=http://localhost:11434
OLLAMA_LLM_TAG=deepseek-r1:14b
QDRANT_URL=http://localhost:6333
EMBEDDING_URL=http://localhost:8001
RERANKER_URL=http://localhost:8002
```

- [ ] **Step 4: Create empty `__init__.py` files and `.gitkeep` placeholders**

```bash
mkdir -p src/microwave_rag tests data/raw data/interim data/processed
type nul > src/microwave_rag/__init__.py
type nul > tests/__init__.py
type nul > data/raw/.gitkeep
type nul > data/interim/.gitkeep
type nul > data/processed/.gitkeep
```

(On PowerShell: `New-Item -ItemType File <path>` instead of `type nul`.)

- [ ] **Step 5: Install package and verify**

Run: `pip install -e .[dev]`
Expected: installs successfully; `python -c "import microwave_rag"` exits 0.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml .gitignore .env.example src/ tests/ data/
git commit -m "feat: project skeleton with deps and dev tooling"
```

---

## Task 2: 配置与日志

**Files:**
- Create: `configs/default.yaml`
- Create: `configs/chunking.yaml`
- Create: `src/microwave_rag/utils/config.py`
- Create: `src/microwave_rag/utils/logger.py`
- Create: `src/microwave_rag/utils/__init__.py`
- Create: `tests/conftest.py`

- [ ] **Step 1: Write `configs/default.yaml`**

```yaml
llm:
  provider: ollama
  host: http://localhost:11434
  model_tag: deepseek-r1:14b
  context_window: 8192
  temperature: 0.1
  num_predict: 1024

embedding:
  url: http://localhost:8001
  dim: 1024
  model_name: BAAI/bge-m3

reranker:
  url: http://localhost:8002
  model_name: BAAI/bge-reranker-v2-m3

tokenizer:
  hf_repo: deepseek-ai/DeepSeek-R1-Distill-Qwen-14B   # R1-14B 蒸馏自 Qwen-14B，沿用 Qwen2.5 tokenizer
  cache_dir: .cache/tokenizers

paths:
  raw_dir: data/raw
  interim_dir: data/interim
  processed_dir: data/processed
```

- [ ] **Step 2: Write `configs/chunking.yaml`**

```yaml
target_tokens: 800
min_tokens: 400
max_tokens: 1500
overlap_sentences: 1

# Words that bind a sentence to its predecessor (no split before)
glue_phrases:
  - "代入"
  - "将式"
  - "由此可得"
  - "由此可知"
  - "因此"
  - "所以"
  - "化简得"
  - "整理得"
  - "整理后"
  - "不难看出"
  - "同理"
  - "类似地"
  - "注意到"
  - "观察到"
  - "综上"
  - "由式"
  - "代入上式"
  - "可得"

formula_atoms:
  display_block_re: "\\$\\$.*?\\$\\$"
  equation_envs:
    - equation
    - align
    - eqnarray
    - gather

context_summary:
  max_tokens: 120
  min_tokens: 30
```

- [ ] **Step 3: Write `src/microwave_rag/utils/config.py`**

```python
from __future__ import annotations
from pathlib import Path
from typing import Any
import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMConfig(BaseModel):
    provider: str = "ollama"
    host: str = "http://localhost:11434"
    model_tag: str = "deepseek-r1:14b"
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


class AppConfig(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm: LLMConfig = LLMConfig()
    embedding: EmbeddingConfig = EmbeddingConfig()
    reranker: RerankerConfig = RerankerConfig()
    tokenizer: TokenizerConfig = TokenizerConfig()
    paths: PathsConfig = PathsConfig()
    chunking: ChunkingConfig = ChunkingConfig()


def load_config(
    default_path: str | Path = "configs/default.yaml",
    chunking_path: str | Path = "configs/chunking.yaml",
) -> AppConfig:
    base: dict[str, Any] = {}
    for p in [default_path, chunking_path]:
        with open(p, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if Path(p).name == "chunking.yaml":
            base["chunking"] = data
        else:
            base.update(data)
    return AppConfig(**base)
```

- [ ] **Step 4: Write `src/microwave_rag/utils/logger.py`**

```python
import sys
from loguru import logger

logger.remove()
logger.add(
    sys.stderr,
    level="INFO",
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
)


def get_logger(name: str | None = None):
    return logger.bind(component=name) if name else logger
```

- [ ] **Step 5: Write `src/microwave_rag/utils/__init__.py`**

```python
from microwave_rag.utils.config import AppConfig, load_config
from microwave_rag.utils.logger import get_logger

__all__ = ["AppConfig", "load_config", "get_logger"]
```

- [ ] **Step 6: Write `tests/conftest.py`**

```python
import pytest
from pathlib import Path
from microwave_rag.utils import load_config, AppConfig


@pytest.fixture(scope="session")
def project_root() -> Path:
    return Path(__file__).parent.parent


@pytest.fixture(scope="session")
def app_config(project_root: Path) -> AppConfig:
    return load_config(
        project_root / "configs" / "default.yaml",
        project_root / "configs" / "chunking.yaml",
    )


@pytest.fixture(scope="session")
def fixtures_dir(project_root: Path) -> Path:
    return project_root / "tests" / "fixtures"
```

- [ ] **Step 7: Smoke test config loads**

Run: `python -c "from microwave_rag.utils import load_config; c=load_config(); print(c.llm.model_tag, c.chunking.target_tokens)"`
Expected: `deepseek-r1:14b 800`

- [ ] **Step 8: Commit**

```bash
git add configs/ src/ tests/
git commit -m "feat: pydantic config + loguru + pytest scaffolding"
```

---

## Task 3: Docker Compose（Qdrant + Ollama 检查）

**Files:**
- Create: `docker-compose.yml`

- [ ] **Step 1: Write `docker-compose.yml`**

```yaml
services:
  qdrant:
    image: qdrant/qdrant:v1.10.1
    container_name: mwrag-qdrant
    ports:
      - "6333:6333"
      - "6334:6334"
    volumes:
      - ./qdrant_storage:/qdrant/storage
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "wget", "-q", "--spider", "http://localhost:6333/healthz"]
      interval: 10s
      retries: 5

  embedding:
    build: ./services/embedding_server
    container_name: mwrag-embedding
    ports:
      - "8001:8001"
    environment:
      - MODEL_NAME=BAAI/bge-m3
      - DEVICE=cpu  # set cuda when LLM is not on GPU
    volumes:
      - ./.cache/hf:/root/.cache/huggingface
    restart: unless-stopped
    profiles: ["full"]

  reranker:
    build: ./services/reranker_server
    container_name: mwrag-reranker
    ports:
      - "8002:8002"
    environment:
      - MODEL_NAME=BAAI/bge-reranker-v2-m3
      - DEVICE=cpu
    volumes:
      - ./.cache/hf:/root/.cache/huggingface
    restart: unless-stopped
    profiles: ["full"]
```

> Ollama 由用户在宿主机本地跑（`ollama serve`），不进 compose，原因：用户已 `ollama pull deepseek-r1:14b` 完成；进 compose 会引入额外 GPU 透传配置，本地工作站没必要。Profiles `full` 用于一键启停 embedding/reranker。

- [ ] **Step 2: Start Qdrant**

Run: `docker compose up -d qdrant`
Expected: `mwrag-qdrant` 容器为 running 状态。

- [ ] **Step 3: Verify Qdrant reachable**

Run: `curl http://localhost:6333/healthz`
Expected: HTTP 200，body `healthz check passed`。

- [ ] **Step 4: Verify Ollama LLM tag locally**

Run: `ollama list`
Expected: 列表中包含 `deepseek-r1:14b`（或对应 tag）。若不同，更新 `configs/default.yaml.llm.model_tag` 与 `.env`。

- [ ] **Step 5: Smoke-call LLM**

Run: `ollama run deepseek-r1:14b "用一句话介绍传输线"`
Expected: 返回一段中文文字，无错误。

- [ ] **Step 6: Commit**

```bash
git add docker-compose.yml
git commit -m "feat: docker-compose for qdrant; embedding/reranker behind 'full' profile"
```

---

## Task 4: Embedding 服务（bge-m3, FastAPI）

**Files:**
- Create: `services/embedding_server/server.py`
- Create: `services/embedding_server/Dockerfile`
- Create: `services/embedding_server/requirements.txt`

- [ ] **Step 1: Write `requirements.txt`**

```
fastapi==0.111.0
uvicorn[standard]==0.30.0
pydantic==2.7.1
FlagEmbedding==1.2.10
torch==2.3.0
numpy==1.26.4
```

- [ ] **Step 2: Write `server.py`**

```python
from __future__ import annotations
import os
from typing import Literal
from fastapi import FastAPI
from pydantic import BaseModel
from FlagEmbedding import BGEM3FlagModel

MODEL_NAME = os.environ.get("MODEL_NAME", "BAAI/bge-m3")
DEVICE = os.environ.get("DEVICE", "cpu")

app = FastAPI(title="bge-m3 embedding server")
model: BGEM3FlagModel | None = None


class EmbedRequest(BaseModel):
    texts: list[str]
    return_dense: bool = True
    return_sparse: bool = True
    return_colbert: bool = False
    max_length: int = 8192


class EmbedResponse(BaseModel):
    dense: list[list[float]] | None = None
    sparse: list[dict[str, float]] | None = None
    colbert: list[list[list[float]]] | None = None


@app.on_event("startup")
def load_model() -> None:
    global model
    use_fp16 = DEVICE.startswith("cuda")
    model = BGEM3FlagModel(MODEL_NAME, use_fp16=use_fp16, device=DEVICE)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok", "model": MODEL_NAME, "device": DEVICE}


@app.post("/embed", response_model=EmbedResponse)
def embed(req: EmbedRequest) -> EmbedResponse:
    assert model is not None
    out = model.encode(
        req.texts,
        return_dense=req.return_dense,
        return_sparse=req.return_sparse,
        return_colbert_vecs=req.return_colbert,
        max_length=req.max_length,
    )
    resp = EmbedResponse()
    if req.return_dense:
        resp.dense = [v.tolist() for v in out["dense_vecs"]]
    if req.return_sparse:
        resp.sparse = [
            {str(k): float(v) for k, v in lex.items()}
            for lex in out["lexical_weights"]
        ]
    if req.return_colbert:
        resp.colbert = [m.tolist() for m in out["colbert_vecs"]]
    return resp
```

- [ ] **Step 3: Write `Dockerfile`**

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY server.py .
EXPOSE 8001
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8001"]
```

- [ ] **Step 4: Build and run with profile**

Run: `docker compose --profile full build embedding && docker compose --profile full up -d embedding`
Expected: container `mwrag-embedding` running. First start downloads bge-m3 (~2.3GB) into `.cache/hf`, takes 3–5 min.

- [ ] **Step 5: Verify health**

Run: `curl http://localhost:8001/healthz`
Expected: `{"status":"ok","model":"BAAI/bge-m3","device":"cpu"}`.

- [ ] **Step 6: Test embed roundtrip**

Run:
```bash
curl -X POST http://localhost:8001/embed \
  -H "content-type: application/json" \
  -d '{"texts":["传输线特性阻抗"], "return_dense":true, "return_sparse":true}'
```
Expected: JSON with `dense` array (length 1, vector dim 1024) and `sparse` non-empty.

- [ ] **Step 7: Commit**

```bash
git add services/embedding_server/
git commit -m "feat: bge-m3 FastAPI embedding service with dense+sparse"
```

---

## Task 5: Reranker 服务（bge-reranker-v2-m3）

**Files:**
- Create: `services/reranker_server/server.py`
- Create: `services/reranker_server/Dockerfile`
- Create: `services/reranker_server/requirements.txt`

- [ ] **Step 1: Write `requirements.txt`**

```
fastapi==0.111.0
uvicorn[standard]==0.30.0
pydantic==2.7.1
FlagEmbedding==1.2.10
torch==2.3.0
```

- [ ] **Step 2: Write `server.py`**

```python
from __future__ import annotations
import os
from fastapi import FastAPI
from pydantic import BaseModel
from FlagEmbedding import FlagReranker

MODEL_NAME = os.environ.get("MODEL_NAME", "BAAI/bge-reranker-v2-m3")
DEVICE = os.environ.get("DEVICE", "cpu")

app = FastAPI(title="bge-reranker server")
model: FlagReranker | None = None


class RerankRequest(BaseModel):
    query: str
    candidates: list[str]
    top_n: int | None = None


class RerankItem(BaseModel):
    index: int
    score: float


class RerankResponse(BaseModel):
    results: list[RerankItem]


@app.on_event("startup")
def load_model() -> None:
    global model
    use_fp16 = DEVICE.startswith("cuda")
    model = FlagReranker(MODEL_NAME, use_fp16=use_fp16, device=DEVICE)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok", "model": MODEL_NAME, "device": DEVICE}


@app.post("/rerank", response_model=RerankResponse)
def rerank(req: RerankRequest) -> RerankResponse:
    assert model is not None
    pairs = [(req.query, c) for c in req.candidates]
    scores = model.compute_score(pairs, normalize=True)
    if isinstance(scores, float):
        scores = [scores]
    items = [RerankItem(index=i, score=float(s)) for i, s in enumerate(scores)]
    items.sort(key=lambda x: x.score, reverse=True)
    if req.top_n is not None:
        items = items[: req.top_n]
    return RerankResponse(results=items)
```

- [ ] **Step 3: Write `Dockerfile`**

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY server.py .
EXPOSE 8002
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8002"]
```

- [ ] **Step 4: Build and run**

Run: `docker compose --profile full build reranker && docker compose --profile full up -d reranker`
Expected: container `mwrag-reranker` running.

- [ ] **Step 5: Verify and test**

Run:
```bash
curl http://localhost:8002/healthz
curl -X POST http://localhost:8002/rerank \
  -H "content-type: application/json" \
  -d '{"query":"传输线特性阻抗","candidates":["特性阻抗 Z0=sqrt(L/C)","史密斯圆图","驻波比"]}'
```
Expected: 第一个候选 score 最高。

- [ ] **Step 6: Commit**

```bash
git add services/reranker_server/
git commit -m "feat: bge-reranker-v2-m3 FastAPI service"
```

---

## Task 6: Ollama 客户端（DeepSeek-R1-14B）

**Files:**
- Create: `src/microwave_rag/generation/__init__.py`
- Create: `src/microwave_rag/generation/ollama_client.py`
- Create: `tests/test_ollama_client.py`

- [ ] **Step 1: Write the failing test `tests/test_ollama_client.py`**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_ollama_client.py -v`
Expected: ImportError / ModuleNotFoundError on `OllamaClient`.

- [ ] **Step 3: Write `src/microwave_rag/generation/__init__.py`**

```python
from microwave_rag.generation.ollama_client import OllamaClient, strip_think

__all__ = ["OllamaClient", "strip_think"]
```

- [ ] **Step 4: Write `src/microwave_rag/generation/ollama_client.py`**

```python
from __future__ import annotations
from typing import Any
import re
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*\Z", re.DOTALL)


def strip_think(text: str) -> str:
    """Remove <think>...</think> blocks emitted by DeepSeek-R1.

    - Removes well-formed <think>...</think> spans (greedy across newlines).
    - If output starts with an unclosed <think> (truncated reasoning), returns
      empty string — the model never emitted a real answer.
    """
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    return cleaned.strip()


class OllamaClient:
    def __init__(
        self,
        host: str,
        model_tag: str,
        timeout: float = 300.0,
        strip_reasoning: bool = True,
    ) -> None:
        self.host = host.rstrip("/")
        self.model_tag = model_tag
        self.timeout = timeout
        self.strip_reasoning = strip_reasoning

    def _build_payload(
        self,
        system: str,
        user: str,
        max_tokens: int,
        temperature: float,
    ) -> dict[str, Any]:
        return {
            "model": self.model_tag,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
            },
            "stream": False,
        }

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    def generate(
        self,
        system: str,
        user: str,
        max_tokens: int = 512,
        temperature: float = 0.1,
    ) -> str:
        payload = self._build_payload(system, user, max_tokens, temperature)
        with httpx.Client(timeout=self.timeout) as c:
            r = c.post(f"{self.host}/api/chat", json=payload)
            r.raise_for_status()
            data = r.json()
        content = data["message"]["content"]
        return strip_think(content) if self.strip_reasoning else content
```

- [ ] **Step 5: Configure pytest integration mark**

Append to `pyproject.toml` `[tool.pytest.ini_options]`:

```toml
markers = [
    "integration: requires running services (ollama/embedding/reranker)",
]
```

- [ ] **Step 6: Run unit test**

Run: `pytest tests/test_ollama_client.py::test_ollama_client_constructs_payload -v`
Expected: PASS.

- [ ] **Step 7: Run integration test (Ollama must be running)**

Run: `pytest tests/test_ollama_client.py -m integration -v`
Expected: PASS, output contains Chinese characters.

- [ ] **Step 8: Commit**

```bash
git add src/microwave_rag/generation/ tests/test_ollama_client.py pyproject.toml
git commit -m "feat: ollama client wrapper with retry; integration tested against deepseek-r1:14b"
```

---

## Task 7: Tokenizer 工具（Qwen2.5，R1-14B 蒸馏底模）

**Files:**
- Create: `src/microwave_rag/utils/tokenizer.py`
- Create: `tests/test_tokenizer.py`

- [ ] **Step 1: Write the failing test**

```python
import pytest
from microwave_rag.utils.tokenizer import get_tokenizer, count_tokens


@pytest.mark.integration  # downloads HF tokenizer first time
def test_count_tokens_chinese(app_config):
    tk = get_tokenizer(app_config.tokenizer.hf_repo, app_config.tokenizer.cache_dir)
    n = count_tokens("传输线方程的解", tk)
    assert 3 <= n <= 12


def test_count_tokens_with_explicit_tokenizer():
    class FakeTok:
        def encode(self, s, add_special_tokens=False):
            return list(range(len(s)))
    n = count_tokens("hello", FakeTok())
    assert n == 5
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_tokenizer.py::test_count_tokens_with_explicit_tokenizer -v`
Expected: FAIL — no module.

- [ ] **Step 3: Write `tokenizer.py`**

```python
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
from typing import Protocol


class TokenizerLike(Protocol):
    def encode(self, s: str, add_special_tokens: bool = False) -> list[int]: ...


@lru_cache(maxsize=4)
def get_tokenizer(hf_repo: str, cache_dir: str | None = None) -> TokenizerLike:
    from transformers import AutoTokenizer
    kwargs: dict = {"trust_remote_code": True}
    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        kwargs["cache_dir"] = cache_dir
    return AutoTokenizer.from_pretrained(hf_repo, **kwargs)


def count_tokens(text: str, tokenizer: TokenizerLike) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))
```

- [ ] **Step 4: Run unit test**

Run: `pytest tests/test_tokenizer.py::test_count_tokens_with_explicit_tokenizer -v`
Expected: PASS.

- [ ] **Step 5: Run integration test (downloads tokenizer ~1MB)**

Run: `pytest tests/test_tokenizer.py -m integration -v`
Expected: PASS. Note: if `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B` HF repo name differs, override via env or update `configs/default.yaml`.

- [ ] **Step 6: Commit**

```bash
git add src/microwave_rag/utils/tokenizer.py tests/test_tokenizer.py
git commit -m "feat: deepseek tokenizer wrapper with token counting"
```

---

## Task 8: MD 清洗器

**Files:**
- Create: `src/microwave_rag/preprocessing/__init__.py`
- Create: `src/microwave_rag/preprocessing/md_cleaner.py`
- Create: `tests/fixtures/tiny_chapter_raw.md`
- Create: `tests/test_md_cleaner.py`

- [ ] **Step 1: Create fixture `tests/fixtures/tiny_chapter_raw.md`**

```markdown
# 第3章 传输线

## 3.1 传输线方程

传输线上的电压电流满足电报方程：

$$
\frac{\partial V}{\partial z} = -L \frac{\partial I}{\partial t}
$$

$
\frac{\partial I}{\partial z} = -C \frac{\partial V}{\partial t}

将上式联立可得波动方程  $ E = mc^2 之间的关系。

## 3.2 特性阻抗

定义特性阻抗  $Z_0  = \sqrt{L/C}$  ，其中 \$L\$ 为单位长度电感。
```

This fixture intentionally contains: an unclosed `$$` block (line 11–13 missing closing `$$`), an unclosed inline `$E = mc^2`, an extra space inside `$Z_0  =`, and escaped `\$L\$`.

- [ ] **Step 2: Write the failing test `tests/test_md_cleaner.py`**

```python
from pathlib import Path
import pytest
from microwave_rag.preprocessing.md_cleaner import clean_md


@pytest.fixture
def raw_md(fixtures_dir: Path) -> str:
    return (fixtures_dir / "tiny_chapter_raw.md").read_text(encoding="utf-8")


def test_unclosed_inline_dollar_is_closed(raw_md: str):
    cleaned = clean_md(raw_md)
    # inline formula must be balanced: each line's $ count is even
    for line in cleaned.splitlines():
        assert line.count("$") % 2 == 0, f"unbalanced inline $: {line!r}"


def test_display_block_balanced(raw_md: str):
    cleaned = clean_md(raw_md)
    assert cleaned.count("$$") % 2 == 0


def test_escaped_dollar_left_alone(raw_md: str):
    cleaned = clean_md(raw_md)
    assert r"\$L\$" in cleaned


def test_collapse_double_spaces_in_inline_formula(raw_md: str):
    cleaned = clean_md(raw_md)
    assert "$Z_0 = \\sqrt{L/C}$" in cleaned or "$Z_0  =" not in cleaned


def test_does_not_strip_chapter_headers(raw_md: str):
    cleaned = clean_md(raw_md)
    assert "# 第3章 传输线" in cleaned
    assert "## 3.1 传输线方程" in cleaned
```

- [ ] **Step 3: Run to verify failure**

Run: `pytest tests/test_md_cleaner.py -v`
Expected: ImportError.

- [ ] **Step 4: Write `md_cleaner.py`**

```python
from __future__ import annotations
import regex as re

# Match $..$ but not \$ (escaped) and not $$..$$
_INLINE_DOLLAR_RE = re.compile(r"(?<!\\)(?<!\$)\$(?!\$)([^$\n]+?)(?<!\\)\$(?!\$)")
_DISPLAY_BLOCK_RE = re.compile(r"\$\$(?:[^$]|\$(?!\$))+?\$\$", re.DOTALL)


def _balance_display_blocks(text: str) -> str:
    """If $$ count is odd, append closing $$ at end of paragraph."""
    if text.count("$$") % 2 == 0:
        return text
    # Find last $$ and look for next blank line; if none, append.
    parts = text.split("\n\n")
    fixed: list[str] = []
    for p in parts:
        if p.count("$$") % 2 == 1:
            p = p + "\n$$"
        fixed.append(p)
    return "\n\n".join(fixed)


def _balance_inline_dollars(text: str) -> str:
    """For each non-empty line, if number of unescaped $ is odd
    (excluding $$ blocks), close the trailing one at end of paragraph."""
    out_lines: list[str] = []
    for line in text.splitlines():
        # Skip lines that are part of $$ block (caller balances first)
        if line.strip().startswith("$$") or line.strip().endswith("$$"):
            out_lines.append(line)
            continue
        # Replace escaped \$ to placeholder
        tmp = line.replace(r"\$", "\x00")
        # Remove $$ pairs (already balanced)
        tmp_no_block = re.sub(r"\$\$", "", tmp)
        if tmp_no_block.count("$") % 2 == 1:
            line = line + "$"
        out_lines.append(line)
    return "\n".join(out_lines)


def _normalize_inline_whitespace(text: str) -> str:
    """Collapse double spaces inside inline formulas, preserving content."""
    def repl(m: re.Match) -> str:
        inner = re.sub(r"\s+", " ", m.group(1)).strip()
        return f"${inner}$"
    return _INLINE_DOLLAR_RE.sub(repl, text)


def clean_md(text: str) -> str:
    text = _balance_display_blocks(text)
    text = _balance_inline_dollars(text)
    text = _normalize_inline_whitespace(text)
    return text
```

- [ ] **Step 5: Write `src/microwave_rag/preprocessing/__init__.py`**

```python
from microwave_rag.preprocessing.md_cleaner import clean_md

__all__ = ["clean_md"]
```

- [ ] **Step 6: Run tests**

Run: `pytest tests/test_md_cleaner.py -v`
Expected: ALL PASS.

- [ ] **Step 7: Commit**

```bash
git add src/microwave_rag/preprocessing/ tests/test_md_cleaner.py tests/fixtures/tiny_chapter_raw.md
git commit -m "feat: md cleaner fixes unbalanced \$ and collapses whitespace"
```

---

## Task 9: 公式标准化器

**Files:**
- Modify: `src/microwave_rag/preprocessing/__init__.py`
- Create: `src/microwave_rag/preprocessing/formula_normalizer.py`
- Create: `tests/fixtures/tiny_chapter_clean.md`
- Create: `tests/test_formula_normalizer.py`

设计：检测 display 块尾部的公式编号（多种形式：`(2-15)`、`(2.15)`、`\tag{2-15}`、`\eqno(2-15)`、中文括号 `（2-15）`），统一在公式块后注入 HTML 注释 `<!--formula-id:2-15-->`，便于后续 chunking 抓取。Body 中的引用形式（如"代入式(2-15)"）不动。

- [ ] **Step 1: Create `tests/fixtures/tiny_chapter_clean.md`**

```markdown
# 第3章 传输线

## 3.1 传输线方程

传输线上的电压电流满足电报方程：

$$
\frac{\partial V}{\partial z} = -L \frac{\partial I}{\partial t} \quad (3-1)
$$

$$
\frac{\partial I}{\partial z} = -C \frac{\partial V}{\partial t} \tag{3-2}
$$

由式(3-1)与(3-2)联立可得波动方程。

## 3.2 特性阻抗

定义特性阻抗：

$$
Z_0 = \sqrt{\frac{L}{C}} \eqno{(3-3)}
$$

代入式(3-3)即可计算 $Z_0$。
```

- [ ] **Step 2: Write the failing test**

```python
from pathlib import Path
import pytest
from microwave_rag.preprocessing.formula_normalizer import (
    normalize_formulas,
    extract_formula_id_from_block,
)


@pytest.fixture
def clean_md(fixtures_dir: Path) -> str:
    return (fixtures_dir / "tiny_chapter_clean.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("block,expected", [
    (r"$$ x = 1 \quad (3-1) $$", "3-1"),
    (r"$$ y = 2 \tag{3-2} $$", "3-2"),
    (r"$$ z = 3 \eqno{(3-3)} $$", "3-3"),
    (r"$$ w = 4 （3-4） $$", "3-4"),  # CJK parens
    (r"$$ no number $$", None),
])
def test_extract_formula_id(block, expected):
    assert extract_formula_id_from_block(block) == expected


def test_normalize_injects_html_comment(clean_md: str):
    out = normalize_formulas(clean_md)
    assert "<!--formula-id:3-1-->" in out
    assert "<!--formula-id:3-2-->" in out
    assert "<!--formula-id:3-3-->" in out


def test_normalize_preserves_body_references(clean_md: str):
    out = normalize_formulas(clean_md)
    assert "由式(3-1)与(3-2)联立" in out
    assert "代入式(3-3)" in out


def test_normalize_idempotent(clean_md: str):
    out1 = normalize_formulas(clean_md)
    out2 = normalize_formulas(out1)
    assert out1 == out2
```

- [ ] **Step 3: Run to verify failure**

Run: `pytest tests/test_formula_normalizer.py -v`
Expected: ImportError.

- [ ] **Step 4: Write `formula_normalizer.py`**

```python
from __future__ import annotations
import regex as re

_FORMULA_ID_PATTERNS = [
    re.compile(r"\\tag\{([^}]+)\}"),
    re.compile(r"\\eqno\{?\(?([\w.\-]+)\)?\}?"),
    # ASCII or CJK parentheses around id like 3-1, 3.1, A.2
    re.compile(r"[\(（]\s*([0-9A-Za-z]+(?:[.\-][0-9A-Za-z]+)+)\s*[\)）]"),
]
_DISPLAY_BLOCK_RE = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
_EXISTING_COMMENT_RE = re.compile(r"<!--formula-id:[^>]+-->")


def extract_formula_id_from_block(block: str) -> str | None:
    inner = block.strip()
    if inner.startswith("$$") and inner.endswith("$$"):
        inner = inner[2:-2]
    for pat in _FORMULA_ID_PATTERNS:
        m = pat.search(inner)
        if m:
            return m.group(1)
    return None


def normalize_formulas(md: str) -> str:
    """Append `<!--formula-id:X-->` after each $$ block whose id can be parsed.
    Idempotent: skips blocks already followed by a formula-id comment.
    """
    out_parts: list[str] = []
    cursor = 0
    for m in _DISPLAY_BLOCK_RE.finditer(md):
        out_parts.append(md[cursor : m.end()])
        # Check if a formula-id comment already follows
        tail = md[m.end() : m.end() + 80]
        if _EXISTING_COMMENT_RE.match(tail.lstrip()):
            cursor = m.end()
            continue
        fid = extract_formula_id_from_block(m.group(0))
        if fid:
            out_parts.append(f"\n<!--formula-id:{fid}-->")
        cursor = m.end()
    out_parts.append(md[cursor:])
    return "".join(out_parts)
```

- [ ] **Step 5: Update package exports**

Modify `src/microwave_rag/preprocessing/__init__.py`:

```python
from microwave_rag.preprocessing.md_cleaner import clean_md
from microwave_rag.preprocessing.formula_normalizer import (
    normalize_formulas,
    extract_formula_id_from_block,
)

__all__ = ["clean_md", "normalize_formulas", "extract_formula_id_from_block"]
```

- [ ] **Step 6: Run tests**

Run: `pytest tests/test_formula_normalizer.py -v`
Expected: ALL PASS.

- [ ] **Step 7: Commit**

```bash
git add src/microwave_rag/preprocessing/ tests/test_formula_normalizer.py tests/fixtures/tiny_chapter_clean.md
git commit -m "feat: formula normalizer attaches formula-id html comments idempotently"
```

---

## Task 10: 章节树解析器

**Files:**
- Modify: `src/microwave_rag/preprocessing/__init__.py`
- Create: `src/microwave_rag/preprocessing/structure_parser.py`
- Create: `tests/fixtures/tiny_chapter_normalized.md`
- Create: `tests/test_structure_parser.py`

- [ ] **Step 1: Create fixture (a normalized 2-section sample)**

`tests/fixtures/tiny_chapter_normalized.md`:

```markdown
# 第3章 传输线

引言段落。

## 3.1 传输线方程

传输线上的电压电流满足电报方程：

$$
\frac{\partial V}{\partial z} = -L \frac{\partial I}{\partial t} \quad (3-1)
$$
<!--formula-id:3-1-->

由此可得波动方程。

### 3.1.1 解的形式

讨论无损线特例。

## 3.2 特性阻抗

定义特性阻抗：

$$
Z_0 = \sqrt{\frac{L}{C}} \eqno{(3-3)}
$$
<!--formula-id:3-3-->

代入式(3-3)即可计算 $Z_0$。
```

- [ ] **Step 2: Write the failing test `tests/test_structure_parser.py`**

```python
from pathlib import Path
import pytest
from microwave_rag.preprocessing.structure_parser import parse_structure, SectionNode


@pytest.fixture
def normalized_md(fixtures_dir: Path) -> str:
    return (fixtures_dir / "tiny_chapter_normalized.md").read_text(encoding="utf-8")


def test_root_has_one_chapter(normalized_md: str):
    tree = parse_structure(normalized_md)
    assert len(tree) == 1
    assert tree[0].title == "第3章 传输线"
    assert tree[0].level == 1


def test_chapter_has_two_sections(normalized_md: str):
    tree = parse_structure(normalized_md)
    chapter = tree[0]
    assert len(chapter.children) == 2
    assert [c.title for c in chapter.children] == ["3.1 传输线方程", "3.2 特性阻抗"]


def test_subsection_under_31(normalized_md: str):
    tree = parse_structure(normalized_md)
    sec31 = tree[0].children[0]
    assert len(sec31.children) == 1
    assert sec31.children[0].title == "3.1.1 解的形式"
    assert sec31.children[0].level == 3


def test_section_path_property(normalized_md: str):
    tree = parse_structure(normalized_md)
    sec311 = tree[0].children[0].children[0]
    assert sec311.path == ["第3章 传输线", "3.1 传输线方程", "3.1.1 解的形式"]


def test_char_range_covers_all(normalized_md: str):
    tree = parse_structure(normalized_md)
    chapter = tree[0]
    start, end = chapter.char_range
    assert start == 0
    assert end == len(normalized_md)


def test_leaf_content_includes_formula(normalized_md: str):
    tree = parse_structure(normalized_md)
    sec32 = tree[0].children[1]
    body = normalized_md[sec32.char_range[0] : sec32.char_range[1]]
    assert "Z_0 = \\sqrt" in body
    assert "<!--formula-id:3-3-->" in body
```

- [ ] **Step 3: Run to verify failure**

Run: `pytest tests/test_structure_parser.py -v`
Expected: ImportError.

- [ ] **Step 4: Write `structure_parser.py`**

```python
from __future__ import annotations
from dataclasses import dataclass, field
import regex as re

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)


@dataclass
class SectionNode:
    title: str
    level: int
    char_range: tuple[int, int]
    children: list["SectionNode"] = field(default_factory=list)
    parent: "SectionNode | None" = None

    @property
    def path(self) -> list[str]:
        out: list[str] = []
        node: SectionNode | None = self
        while node is not None:
            out.append(node.title)
            node = node.parent
        return list(reversed(out))


def parse_structure(md: str) -> list[SectionNode]:
    headings: list[tuple[int, int, str, int]] = []  # (level, start, title, end_marker_pos)
    for m in _HEADING_RE.finditer(md):
        level = len(m.group(1))
        title = m.group(2).strip()
        headings.append((level, m.start(), title, m.end()))

    if not headings:
        return []

    nodes: list[SectionNode] = []
    for i, (level, start, title, _) in enumerate(headings):
        end = headings[i + 1][1] if i + 1 < len(headings) else len(md)
        nodes.append(SectionNode(title=title, level=level, char_range=(start, end)))

    # Build tree
    roots: list[SectionNode] = []
    stack: list[SectionNode] = []
    for n in nodes:
        while stack and stack[-1].level >= n.level:
            stack.pop()
        if stack:
            stack[-1].children.append(n)
            n.parent = stack[-1]
        else:
            roots.append(n)
        stack.append(n)

    # Adjust char_range so a parent ends at its last descendant's end
    def fix_range(node: SectionNode) -> None:
        for c in node.children:
            fix_range(c)
        if node.children:
            node.char_range = (node.char_range[0], node.children[-1].char_range[1])

    for r in roots:
        fix_range(r)
    if roots:
        roots[0] = SectionNode(
            title=roots[0].title,
            level=roots[0].level,
            char_range=(0, roots[-1].char_range[1]),
            children=roots[0].children,
        )
        # Re-link parents on first root after replacement
        for c in roots[0].children:
            c.parent = roots[0]
    return roots
```

- [ ] **Step 5: Update preprocessing `__init__.py`**

```python
from microwave_rag.preprocessing.md_cleaner import clean_md
from microwave_rag.preprocessing.formula_normalizer import (
    normalize_formulas,
    extract_formula_id_from_block,
)
from microwave_rag.preprocessing.structure_parser import parse_structure, SectionNode

__all__ = [
    "clean_md",
    "normalize_formulas",
    "extract_formula_id_from_block",
    "parse_structure",
    "SectionNode",
]
```

- [ ] **Step 6: Run tests**

Run: `pytest tests/test_structure_parser.py -v`
Expected: ALL PASS.

- [ ] **Step 7: Commit**

```bash
git add src/microwave_rag/preprocessing/ tests/test_structure_parser.py tests/fixtures/tiny_chapter_normalized.md
git commit -m "feat: parse markdown headings into a section tree with char ranges"
```

---

## Task 11: Segment 解析器（text / formula_atom / table_atom / list_atom）

**Files:**
- Create: `src/microwave_rag/chunking/__init__.py`
- Create: `src/microwave_rag/chunking/segments.py`
- Create: `tests/test_segments.py`

设计：把一段叶子小节文本切成有序的 `Segment` 序列。每个 segment 是 `text` 或一个不可分原子（formula / table / list）。后续 splitter 在 segment 边界做切分决策。

- [ ] **Step 1: Write the failing test**

```python
import pytest
from microwave_rag.chunking.segments import (
    parse_segments,
    Segment,
    SegmentKind,
)


def test_pure_text_one_segment():
    md = "这是一段纯文字。还有一句。"
    segs = parse_segments(md)
    assert len(segs) == 1
    assert segs[0].kind == SegmentKind.TEXT
    assert segs[0].text == md


def test_display_formula_is_atom():
    md = "前文。\n\n$$\nE = mc^2 \\tag{1}\n$$\n<!--formula-id:1-->\n\n后文。"
    segs = parse_segments(md)
    kinds = [s.kind for s in segs]
    assert SegmentKind.FORMULA in kinds
    formula_seg = next(s for s in segs if s.kind == SegmentKind.FORMULA)
    assert formula_seg.formula_id == "1"
    assert "E = mc^2" in formula_seg.text


def test_table_atom():
    md = "前文。\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n后文。"
    segs = parse_segments(md)
    kinds = [s.kind for s in segs]
    assert SegmentKind.TABLE in kinds


def test_unordered_list_atom():
    md = "前文。\n\n- 一\n- 二\n- 三\n\n后文。"
    segs = parse_segments(md)
    kinds = [s.kind for s in segs]
    assert SegmentKind.LIST in kinds


def test_segments_are_ordered_and_cover_input():
    md = "前文。\n\n$$\nx=1\n$$\n\n后文。"
    segs = parse_segments(md)
    # Spans must be non-overlapping and increasing
    last_end = -1
    for s in segs:
        assert s.span[0] > last_end
        assert s.span[1] > s.span[0]
        last_end = s.span[1]
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_segments.py -v`
Expected: ImportError.

- [ ] **Step 3: Write `segments.py`**

```python
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
import regex as re


class SegmentKind(str, Enum):
    TEXT = "text"
    FORMULA = "formula"
    TABLE = "table"
    LIST = "list"


@dataclass
class Segment:
    kind: SegmentKind
    text: str
    span: tuple[int, int]
    formula_id: str | None = None


_FORMULA_RE = re.compile(
    r"\$\$.+?\$\$(?:\s*<!--formula-id:([^>]+)-->)?", re.DOTALL
)
_TABLE_RE = re.compile(
    r"(?:^\|[^\n]*\|[ \t]*$\n)+", re.MULTILINE
)
_LIST_RE = re.compile(
    r"(?:^[ \t]*(?:[-*+]|\d+\.)\s+[^\n]+(?:\n|$))+", re.MULTILINE
)


def _collect_atoms(md: str) -> list[Segment]:
    atoms: list[Segment] = []
    for m in _FORMULA_RE.finditer(md):
        atoms.append(Segment(
            kind=SegmentKind.FORMULA,
            text=m.group(0),
            span=(m.start(), m.end()),
            formula_id=m.group(1),
        ))
    for m in _TABLE_RE.finditer(md):
        atoms.append(Segment(
            kind=SegmentKind.TABLE,
            text=m.group(0),
            span=(m.start(), m.end()),
        ))
    for m in _LIST_RE.finditer(md):
        atoms.append(Segment(
            kind=SegmentKind.LIST,
            text=m.group(0),
            span=(m.start(), m.end()),
        ))
    atoms.sort(key=lambda s: s.span[0])
    # Drop overlaps (formula > table > list precedence by sort stability not guaranteed; prefer earlier-discovered formula)
    pruned: list[Segment] = []
    for a in atoms:
        if pruned and a.span[0] < pruned[-1].span[1]:
            continue
        pruned.append(a)
    return pruned


def parse_segments(md: str) -> list[Segment]:
    atoms = _collect_atoms(md)
    out: list[Segment] = []
    cursor = 0
    for atom in atoms:
        if atom.span[0] > cursor:
            text = md[cursor : atom.span[0]]
            if text.strip():
                out.append(Segment(
                    kind=SegmentKind.TEXT,
                    text=text,
                    span=(cursor, atom.span[0]),
                ))
        out.append(atom)
        cursor = atom.span[1]
    if cursor < len(md):
        text = md[cursor:]
        if text.strip():
            out.append(Segment(
                kind=SegmentKind.TEXT,
                text=text,
                span=(cursor, len(md)),
            ))
    return out
```

- [ ] **Step 4: Write chunking `__init__.py`**

```python
from microwave_rag.chunking.segments import Segment, SegmentKind, parse_segments

__all__ = ["Segment", "SegmentKind", "parse_segments"]
```

- [ ] **Step 5: Run tests**

Run: `pytest tests/test_segments.py -v`
Expected: ALL PASS.

- [ ] **Step 6: Commit**

```bash
git add src/microwave_rag/chunking/ tests/test_segments.py
git commit -m "feat: parse markdown into ordered text/formula/table/list segments"
```

---

## Task 12: 公式感知切分器（核心）

**Files:**
- Modify: `src/microwave_rag/chunking/__init__.py`
- Create: `src/microwave_rag/chunking/splitter.py`
- Create: `tests/test_splitter.py`

设计：输入 segment 列表 + token 预算 + 粘连词列表，输出 child chunks。算法：

1. 把 TEXT segment 进一步按句切分，标注每句"开头是否为粘连词"——若是，则与前句绑定为不可拆。
2. 按 segment + 句子序贯消费，累计 token；超过 `target_tokens` 且当前位置不是粘连点时切。
3. 原子 segment 永不内切。
4. 切出新 chunk 时，前置最近 `overlap_sentences` 个文本句 + 上一 chunk 的所有 formula_id 列表（作为内联注释 `<!--prev-formulas:1,2-->`）。

- [ ] **Step 1: Write the failing test `tests/test_splitter.py`**

```python
import pytest
from microwave_rag.chunking.segments import parse_segments
from microwave_rag.chunking.splitter import split_into_chunks, ChildChunk


class FakeTokenizer:
    """1 token per character for predictable testing."""
    def encode(self, s, add_special_tokens=False):
        return list(range(len(s)))


@pytest.fixture
def tk():
    return FakeTokenizer()


def test_short_input_one_chunk(tk):
    md = "短文一句。短文二句。"
    segs = parse_segments(md)
    chunks = split_into_chunks(segs, tokenizer=tk, target_tokens=100, max_tokens=200, min_tokens=5)
    assert len(chunks) == 1
    assert chunks[0].text.strip() == md


def test_formula_block_never_split(tk):
    text = "前文。" * 100
    formula = "$$\nx=y+z\n$$\n<!--formula-id:1-->"
    md = text + "\n\n" + formula + "\n\n" + text
    segs = parse_segments(md)
    chunks = split_into_chunks(
        segs, tokenizer=tk, target_tokens=120, max_tokens=300, min_tokens=20,
    )
    # Every formula occurrence must be intact in exactly one chunk
    formula_count = sum(c.text.count("$$\nx=y+z") for c in chunks)
    assert formula_count == 1
    for c in chunks:
        assert c.text.count("$$") % 2 == 0


def test_glue_phrase_prevents_split_before(tk):
    # Long enough to force a split, with a glue word right at the boundary
    md = "句一。" * 30 + "因此可以推出结论。" + "句尾。" * 20
    segs = parse_segments(md)
    chunks = split_into_chunks(
        segs,
        tokenizer=tk,
        target_tokens=80,
        max_tokens=200,
        min_tokens=10,
        glue_phrases=["因此"],
    )
    # The "因此..." sentence must not start a chunk (it should glue to predecessor)
    for c in chunks:
        assert not c.text.lstrip().startswith("因此")


def test_overlap_sentence_carried_over(tk):
    md = "甲。" * 50 + "乙。" * 50
    segs = parse_segments(md)
    chunks = split_into_chunks(
        segs,
        tokenizer=tk,
        target_tokens=40,
        max_tokens=80,
        min_tokens=10,
        overlap_sentences=1,
    )
    assert len(chunks) >= 2
    # The 2nd chunk should start with the last sentence of the 1st (overlap)
    last_of_first = chunks[0].text.rstrip().rstrip("。").split("。")[-1]
    assert last_of_first in chunks[1].text


def test_prev_formulas_marker_emitted(tk):
    md = "前。" * 30 + "\n\n$$\nA \\tag{1}\n$$\n<!--formula-id:1-->\n\n" + "后。" * 80
    segs = parse_segments(md)
    chunks = split_into_chunks(
        segs, tokenizer=tk, target_tokens=50, max_tokens=120, min_tokens=10,
    )
    # If split happens after the formula, the chunk after must carry prev-formulas marker
    after = [c for c in chunks if "<!--formula-id:1-->" not in c.text]
    if after:
        assert any("<!--prev-formulas:1-->" in c.text for c in after)


def test_chunk_token_count_within_max(tk):
    md = "句子。" * 200
    segs = parse_segments(md)
    chunks = split_into_chunks(
        segs, tokenizer=tk, target_tokens=100, max_tokens=150, min_tokens=20,
    )
    for c in chunks:
        assert c.token_count <= 150
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_splitter.py -v`
Expected: ImportError.

- [ ] **Step 3: Write `splitter.py`**

```python
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Iterable
import regex as re

from microwave_rag.chunking.segments import Segment, SegmentKind
from microwave_rag.utils.tokenizer import count_tokens, TokenizerLike


# CJK + ASCII sentence terminators; keep terminator with the sentence.
_SENT_END_RE = re.compile(r"(?<=[。！？!?；;])(?!$)|(?<=\.)(?=\s)")


@dataclass
class ChildChunk:
    text: str
    token_count: int
    formula_ids: list[str] = field(default_factory=list)
    referenced_prev_formula_ids: list[str] = field(default_factory=list)


def _split_into_sentences(text: str) -> list[str]:
    parts = _SENT_END_RE.split(text)
    return [p for p in parts if p.strip()]


def _starts_with_glue(sentence: str, glue_phrases: Iterable[str]) -> bool:
    s = sentence.lstrip()
    return any(s.startswith(g) for g in glue_phrases)


def _flatten_units(segments: list[Segment]) -> list[dict]:
    """Convert segments into a flat list of 'units' (sentence or atom)."""
    units: list[dict] = []
    for seg in segments:
        if seg.kind == SegmentKind.TEXT:
            for sent in _split_into_sentences(seg.text):
                units.append({"kind": "sentence", "text": sent, "atom": False})
        else:
            units.append({
                "kind": seg.kind.value,
                "text": seg.text,
                "atom": True,
                "formula_id": seg.formula_id if seg.kind == SegmentKind.FORMULA else None,
            })
    return units


def _bind_glue(units: list[dict], glue_phrases: list[str]) -> list[list[dict]]:
    """Group consecutive units where a sentence starts with a glue phrase
    and binds to its predecessor. Each group is an indivisible run."""
    groups: list[list[dict]] = []
    for u in units:
        if (
            groups
            and u["kind"] == "sentence"
            and _starts_with_glue(u["text"], glue_phrases)
        ):
            groups[-1].append(u)
        else:
            groups.append([u])
    return groups


def _group_token_count(group: list[dict], tokenizer: TokenizerLike) -> int:
    return sum(count_tokens(u["text"], tokenizer) for u in group)


def split_into_chunks(
    segments: list[Segment],
    *,
    tokenizer: TokenizerLike,
    target_tokens: int = 800,
    max_tokens: int = 1500,
    min_tokens: int = 400,
    overlap_sentences: int = 1,
    glue_phrases: list[str] | None = None,
) -> list[ChildChunk]:
    glue_phrases = glue_phrases or []
    units = _flatten_units(segments)
    groups = _bind_glue(units, glue_phrases)

    chunks: list[ChildChunk] = []
    current: list[dict] = []
    current_tokens = 0
    last_chunk_formula_ids: list[str] = []

    def flush_with_overlap(carry_overlap: bool) -> None:
        nonlocal current, current_tokens, last_chunk_formula_ids
        if not current:
            return
        text = "".join(u["text"] for u in current)
        ids = [u["formula_id"] for u in current if u.get("formula_id")]
        prev_marker = ""
        if last_chunk_formula_ids:
            prev_marker = f"<!--prev-formulas:{','.join(last_chunk_formula_ids)}-->\n"
        chunks.append(ChildChunk(
            text=prev_marker + text,
            token_count=current_tokens,
            formula_ids=ids,
            referenced_prev_formula_ids=list(last_chunk_formula_ids),
        ))
        last_chunk_formula_ids = ids
        # Carry overlap: last N sentences from current
        if carry_overlap and overlap_sentences > 0:
            sents = [u for u in current if u["kind"] == "sentence"]
            carry = sents[-overlap_sentences:]
            current = list(carry)
            current_tokens = _group_token_count(current, tokenizer)
        else:
            current = []
            current_tokens = 0

    for group in groups:
        g_tokens = _group_token_count(group, tokenizer)
        # If a single group exceeds max (e.g., huge formula), still include it as own chunk.
        if g_tokens > max_tokens and not current:
            current = list(group)
            current_tokens = g_tokens
            flush_with_overlap(carry_overlap=False)
            continue
        if current_tokens + g_tokens > max_tokens:
            flush_with_overlap(carry_overlap=True)
        current.extend(group)
        current_tokens += g_tokens
        if current_tokens >= target_tokens:
            flush_with_overlap(carry_overlap=True)

    if current:
        # Merge tiny tail into previous chunk if below min_tokens
        if chunks and current_tokens < min_tokens:
            tail_text = "".join(u["text"] for u in current)
            tail_ids = [u["formula_id"] for u in current if u.get("formula_id")]
            chunks[-1] = ChildChunk(
                text=chunks[-1].text + tail_text,
                token_count=chunks[-1].token_count + current_tokens,
                formula_ids=chunks[-1].formula_ids + tail_ids,
                referenced_prev_formula_ids=chunks[-1].referenced_prev_formula_ids,
            )
        else:
            flush_with_overlap(carry_overlap=False)

    return chunks
```

- [ ] **Step 4: Update chunking `__init__.py`**

```python
from microwave_rag.chunking.segments import Segment, SegmentKind, parse_segments
from microwave_rag.chunking.splitter import ChildChunk, split_into_chunks

__all__ = ["Segment", "SegmentKind", "parse_segments", "ChildChunk", "split_into_chunks"]
```

- [ ] **Step 5: Run tests**

Run: `pytest tests/test_splitter.py -v`
Expected: ALL PASS.

- [ ] **Step 6: Commit**

```bash
git add src/microwave_rag/chunking/ tests/test_splitter.py
git commit -m "feat: formula-aware splitter with glue-phrase binding and overlap carryover"
```

---

## Task 13: Parent / Child Schema 与 ID 生成

**Files:**
- Create: `src/microwave_rag/chunking/schema.py`
- Modify: `src/microwave_rag/chunking/__init__.py`
- Create: `tests/test_chunk_schema.py`

设计：定义 ParentChunk / ChildChunk 的最终 schema（与 spec 6.5 对齐），把 splitter 输出与 SectionNode 关联，生成稳定 ID。

- [ ] **Step 1: Write the failing test**

```python
from microwave_rag.preprocessing import parse_structure
from microwave_rag.chunking.segments import parse_segments
from microwave_rag.chunking.splitter import split_into_chunks
from microwave_rag.chunking.schema import build_chunks, ParentChunk, ChildChunk


class FakeTok:
    def encode(self, s, add_special_tokens=False):
        return list(range(len(s)))


def test_build_chunks_emits_parents_for_each_leaf():
    md = "# 第1章 概论\n\n## 1.1 引言\n\n短引言段。\n\n## 1.2 历史\n\n短历史段。"
    sections = parse_structure(md)
    parents, children = build_chunks(
        md=md, sections=sections, tokenizer=FakeTok(),
        target_tokens=100, max_tokens=200, min_tokens=5,
    )
    leaf_titles = {p.section_path[-1] for p in parents}
    assert "1.1 引言" in leaf_titles
    assert "1.2 历史" in leaf_titles


def test_child_links_to_parent():
    md = "# 第1章\n\n## 1.1 节\n\n" + "句子。" * 50
    sections = parse_structure(md)
    parents, children = build_chunks(
        md=md, sections=sections, tokenizer=FakeTok(),
        target_tokens=30, max_tokens=80, min_tokens=5,
    )
    parent_ids = {p.id for p in parents}
    for c in children:
        assert c.parent_id in parent_ids


def test_chunk_ids_are_deterministic_and_unique():
    md = "# 第1章\n\n## 1.1 节\n\n" + "句子。" * 30
    sections = parse_structure(md)
    p1, c1 = build_chunks(md=md, sections=sections, tokenizer=FakeTok(),
                          target_tokens=30, max_tokens=80, min_tokens=5)
    p2, c2 = build_chunks(md=md, sections=sections, tokenizer=FakeTok(),
                          target_tokens=30, max_tokens=80, min_tokens=5)
    assert [c.id for c in c1] == [c.id for c in c2]
    assert len({c.id for c in c1}) == len(c1)
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_chunk_schema.py -v`
Expected: ImportError.

- [ ] **Step 3: Write `schema.py`**

```python
from __future__ import annotations
from dataclasses import dataclass, field
import hashlib
import regex as re

from microwave_rag.preprocessing.structure_parser import SectionNode
from microwave_rag.chunking.segments import parse_segments
from microwave_rag.chunking.splitter import split_into_chunks, ChildChunk as _RawChild
from microwave_rag.utils.tokenizer import TokenizerLike, count_tokens


_REF_RE = re.compile(r"[\(（]\s*([0-9A-Za-z]+(?:[.\-][0-9A-Za-z]+)+)\s*[\)）]")


@dataclass
class ParentChunk:
    id: str
    section_path: list[str]
    content: str
    char_range: tuple[int, int]
    token_count: int


@dataclass
class FinalChild:
    id: str
    parent_id: str
    section_path: list[str]
    content: str
    context_summary: str
    formulas_contained: list[str]
    formulas_referenced: list[str]
    referenced_prev_formula_ids: list[str]
    char_range: tuple[int, int]
    token_count: int


def _slug(path: list[str]) -> str:
    raw = " > ".join(path).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:10]


def _leaves(sections: list[SectionNode]) -> list[SectionNode]:
    out: list[SectionNode] = []
    def walk(n: SectionNode) -> None:
        if not n.children:
            out.append(n)
        else:
            for c in n.children:
                walk(c)
    for r in sections:
        walk(r)
    return out


def _extract_referenced(text: str) -> list[str]:
    seen: list[str] = []
    for m in _REF_RE.finditer(text):
        ref = m.group(1)
        if ref not in seen:
            seen.append(ref)
    return seen


def build_chunks(
    *,
    md: str,
    sections: list[SectionNode],
    tokenizer: TokenizerLike,
    target_tokens: int = 800,
    max_tokens: int = 1500,
    min_tokens: int = 400,
    overlap_sentences: int = 1,
    glue_phrases: list[str] | None = None,
) -> tuple[list[ParentChunk], list[FinalChild]]:
    parents: list[ParentChunk] = []
    children: list[FinalChild] = []

    for leaf in _leaves(sections):
        body = md[leaf.char_range[0] : leaf.char_range[1]]
        path = leaf.path
        slug = _slug(path)
        parent_id = f"parent.{slug}"
        parents.append(ParentChunk(
            id=parent_id,
            section_path=path,
            content=body,
            char_range=leaf.char_range,
            token_count=count_tokens(body, tokenizer),
        ))

        segs = parse_segments(body)
        raw_children = split_into_chunks(
            segs,
            tokenizer=tokenizer,
            target_tokens=target_tokens,
            max_tokens=max_tokens,
            min_tokens=min_tokens,
            overlap_sentences=overlap_sentences,
            glue_phrases=glue_phrases or [],
        )
        for i, rc in enumerate(raw_children):
            cid = f"child.{slug}.{i:03d}"
            children.append(FinalChild(
                id=cid,
                parent_id=parent_id,
                section_path=path,
                content=rc.text,
                context_summary="",  # filled in Task 14
                formulas_contained=list(rc.formula_ids),
                formulas_referenced=_extract_referenced(rc.text),
                referenced_prev_formula_ids=list(rc.referenced_prev_formula_ids),
                char_range=leaf.char_range,  # placeholder; refined elsewhere if needed
                token_count=rc.token_count,
            ))

    return parents, children
```

- [ ] **Step 4: Update chunking `__init__.py`**

```python
from microwave_rag.chunking.segments import Segment, SegmentKind, parse_segments
from microwave_rag.chunking.splitter import ChildChunk, split_into_chunks
from microwave_rag.chunking.schema import (
    ParentChunk,
    FinalChild,
    build_chunks,
)

__all__ = [
    "Segment", "SegmentKind", "parse_segments",
    "ChildChunk", "split_into_chunks",
    "ParentChunk", "FinalChild", "build_chunks",
]
```

- [ ] **Step 5: Run tests**

Run: `pytest tests/test_chunk_schema.py -v`
Expected: ALL PASS.

- [ ] **Step 6: Commit**

```bash
git add src/microwave_rag/chunking/ tests/test_chunk_schema.py
git commit -m "feat: parent/child schema with deterministic ids and reference extraction"
```

---

## Task 14: Contextual 摘要增强器

**Files:**
- Create: `configs/prompts/chunk_context.txt`
- Create: `src/microwave_rag/chunking/enricher.py`
- Modify: `src/microwave_rag/chunking/__init__.py`
- Create: `tests/test_enricher.py`

- [ ] **Step 1: Write `configs/prompts/chunk_context.txt`**

```
你是一名《微波电子学》教材索引助手。以下是一段教材原文片段及其所属章节路径。请用 30–120 字、单段中文写一句"上下文摘要"，回答这段内容在教材中处于什么位置、承接什么、引入什么、引用了哪些公式编号。不要复述具体公式或数值，不要使用 LaTeX。

章节路径：
{section_path}

原文片段：
{content}

仅输出摘要正文，不要前缀。
```

- [ ] **Step 2: Write the failing test `tests/test_enricher.py`**

```python
import pytest
from microwave_rag.chunking.schema import FinalChild
from microwave_rag.chunking.enricher import enrich_with_context


class StubLLM:
    def __init__(self):
        self.calls = []

    def generate(self, system, user, max_tokens, temperature):
        self.calls.append({"system": system, "user": user, "max_tokens": max_tokens})
        return f"[摘要] 共 {len(user)} 字"


def _child(content="一段示例", path=None):
    return FinalChild(
        id="child.x.000",
        parent_id="parent.x",
        section_path=path or ["第1章", "1.1 节"],
        content=content,
        context_summary="",
        formulas_contained=[],
        formulas_referenced=[],
        referenced_prev_formula_ids=[],
        char_range=(0, len(content)),
        token_count=len(content),
    )


def test_enrich_fills_context_summary():
    llm = StubLLM()
    children = [_child(), _child("第二段")]
    enriched = enrich_with_context(
        children, llm=llm, prompt_template="路径{section_path}\n正文{content}",
        max_tokens=120,
    )
    assert all(c.context_summary.startswith("[摘要]") for c in enriched)
    assert len(llm.calls) == 2


def test_enrich_skips_already_filled():
    llm = StubLLM()
    c = _child()
    c.context_summary = "已有摘要"
    out = enrich_with_context(
        [c], llm=llm, prompt_template="x", max_tokens=120,
    )
    assert out[0].context_summary == "已有摘要"
    assert llm.calls == []


def test_enrich_uses_section_path_in_prompt():
    llm = StubLLM()
    c = _child(path=["第3章 传输线", "3.2 特性阻抗"])
    enrich_with_context(
        [c], llm=llm,
        prompt_template="P:{section_path}\nC:{content}", max_tokens=120,
    )
    assert "第3章 传输线 > 3.2 特性阻抗" in llm.calls[0]["user"]
```

- [ ] **Step 3: Run to verify failure**

Run: `pytest tests/test_enricher.py -v`
Expected: ImportError.

- [ ] **Step 4: Write `enricher.py`**

```python
from __future__ import annotations
from typing import Protocol, Iterable
from microwave_rag.chunking.schema import FinalChild


class LLMLike(Protocol):
    def generate(
        self, system: str, user: str, max_tokens: int, temperature: float
    ) -> str: ...


SYSTEM = "你是一名严谨的中文教材索引助手。仅输出要求的摘要正文，不要任何前后缀。"


def _format_path(path: list[str]) -> str:
    return " > ".join(path)


def enrich_with_context(
    children: Iterable[FinalChild],
    *,
    llm: LLMLike,
    prompt_template: str,
    max_tokens: int = 120,
    temperature: float = 0.0,
) -> list[FinalChild]:
    out: list[FinalChild] = []
    for c in children:
        if c.context_summary:
            out.append(c)
            continue
        user = prompt_template.format(
            section_path=_format_path(c.section_path),
            content=c.content,
        )
        summary = llm.generate(
            system=SYSTEM, user=user, max_tokens=max_tokens, temperature=temperature
        ).strip()
        c.context_summary = summary
        out.append(c)
    return out
```

- [ ] **Step 5: Update chunking `__init__.py`**

```python
from microwave_rag.chunking.segments import Segment, SegmentKind, parse_segments
from microwave_rag.chunking.splitter import ChildChunk, split_into_chunks
from microwave_rag.chunking.schema import ParentChunk, FinalChild, build_chunks
from microwave_rag.chunking.enricher import enrich_with_context

__all__ = [
    "Segment", "SegmentKind", "parse_segments",
    "ChildChunk", "split_into_chunks",
    "ParentChunk", "FinalChild", "build_chunks",
    "enrich_with_context",
]
```

- [ ] **Step 6: Run tests**

Run: `pytest tests/test_enricher.py -v`
Expected: ALL PASS.

- [ ] **Step 7: Commit**

```bash
git add configs/prompts/ src/microwave_rag/chunking/ tests/test_enricher.py
git commit -m "feat: contextual summary enricher with LLM stub-friendly interface"
```

---

## Task 15: 公式反向索引

**Files:**
- Create: `src/microwave_rag/chunking/formula_indexer.py`
- Modify: `src/microwave_rag/chunking/__init__.py`
- Create: `tests/test_formula_indexer.py`

- [ ] **Step 1: Write the failing test**

```python
from microwave_rag.chunking.schema import FinalChild
from microwave_rag.chunking.formula_indexer import build_formula_index


def _child(cid, contained, referenced):
    return FinalChild(
        id=cid, parent_id="p", section_path=["c"], content="x",
        context_summary="", formulas_contained=contained,
        formulas_referenced=referenced, referenced_prev_formula_ids=[],
        char_range=(0, 1), token_count=1,
    )


def test_index_maps_formula_id_to_chunk():
    children = [
        _child("c1", contained=["3-1", "3-2"], referenced=[]),
        _child("c2", contained=["3-3"], referenced=["3-1"]),
    ]
    idx = build_formula_index(children)
    assert idx["3-1"]["chunk_id"] == "c1"
    assert idx["3-2"]["chunk_id"] == "c1"
    assert idx["3-3"]["chunk_id"] == "c2"


def test_duplicate_formula_id_keeps_first_logged():
    children = [
        _child("c1", contained=["3-1"], referenced=[]),
        _child("c2", contained=["3-1"], referenced=[]),
    ]
    idx = build_formula_index(children)
    # Earliest chunk wins; duplicates surfaced in 'duplicates' list
    assert idx["3-1"]["chunk_id"] == "c1"
    assert "c2" in idx["3-1"]["duplicates"]
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_formula_indexer.py -v`
Expected: ImportError.

- [ ] **Step 3: Write `formula_indexer.py`**

```python
from __future__ import annotations
from typing import Iterable
from microwave_rag.chunking.schema import FinalChild


def build_formula_index(
    children: Iterable[FinalChild],
) -> dict[str, dict]:
    """Returns: {formula_id: {chunk_id, parent_id, duplicates: [...]}}"""
    idx: dict[str, dict] = {}
    for c in children:
        for fid in c.formulas_contained:
            entry = idx.get(fid)
            if entry is None:
                idx[fid] = {
                    "chunk_id": c.id,
                    "parent_id": c.parent_id,
                    "duplicates": [],
                }
            else:
                entry["duplicates"].append(c.id)
    return idx
```

- [ ] **Step 4: Update chunking `__init__.py`**

```python
from microwave_rag.chunking.segments import Segment, SegmentKind, parse_segments
from microwave_rag.chunking.splitter import ChildChunk, split_into_chunks
from microwave_rag.chunking.schema import ParentChunk, FinalChild, build_chunks
from microwave_rag.chunking.enricher import enrich_with_context
from microwave_rag.chunking.formula_indexer import build_formula_index

__all__ = [
    "Segment", "SegmentKind", "parse_segments",
    "ChildChunk", "split_into_chunks",
    "ParentChunk", "FinalChild", "build_chunks",
    "enrich_with_context",
    "build_formula_index",
]
```

- [ ] **Step 5: Run tests**

Run: `pytest tests/test_formula_indexer.py -v`
Expected: ALL PASS.

- [ ] **Step 6: Commit**

```bash
git add src/microwave_rag/chunking/ tests/test_formula_indexer.py
git commit -m "feat: formula reverse index from contained-formula metadata"
```

---

## Task 16: 端到端 Ingest Pipeline + CLI

**Files:**
- Create: `src/microwave_rag/pipeline/__init__.py`
- Create: `src/microwave_rag/pipeline/ingest.py`
- Create: `scripts/run_ingest.py`
- Create: `tests/test_ingest_smoke.py`

- [ ] **Step 1: Write the failing test `tests/test_ingest_smoke.py`**

```python
import json
from pathlib import Path
import pytest

from microwave_rag.pipeline.ingest import run_ingest


class FakeTok:
    def encode(self, s, add_special_tokens=False):
        return list(range(len(s)))


class StubLLM:
    def generate(self, system, user, max_tokens, temperature):
        return "stub-summary"


def test_ingest_writes_three_artifacts(tmp_path: Path, fixtures_dir: Path):
    raw = fixtures_dir / "tiny_chapter_raw.md"
    out = run_ingest(
        raw_md_path=raw,
        out_dir=tmp_path,
        tokenizer=FakeTok(),
        llm=StubLLM(),
        chunking_kwargs=dict(target_tokens=80, max_tokens=200, min_tokens=10),
        prompt_template="路径{section_path}\n正文{content}",
    )
    assert (tmp_path / "parents.jsonl").exists()
    assert (tmp_path / "chunks.jsonl").exists()
    assert (tmp_path / "formula_index.json").exists()

    # Each chunks.jsonl line is valid json with required keys
    with open(tmp_path / "chunks.jsonl", "r", encoding="utf-8") as f:
        lines = [json.loads(l) for l in f if l.strip()]
    assert lines
    for c in lines:
        for k in ("id", "parent_id", "section_path", "content",
                  "context_summary", "formulas_contained",
                  "formulas_referenced", "token_count"):
            assert k in c

    # Counts in 'out' summary match files
    assert out["n_chunks"] == len(lines)
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_ingest_smoke.py -v`
Expected: ImportError.

- [ ] **Step 3: Write `ingest.py`**

```python
from __future__ import annotations
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from microwave_rag.preprocessing import clean_md, normalize_formulas, parse_structure
from microwave_rag.chunking import (
    build_chunks,
    enrich_with_context,
    build_formula_index,
)
from microwave_rag.utils.logger import get_logger
from microwave_rag.utils.tokenizer import TokenizerLike

log = get_logger("ingest")


def run_ingest(
    *,
    raw_md_path: Path,
    out_dir: Path,
    tokenizer: TokenizerLike,
    llm: Any,
    chunking_kwargs: dict[str, Any],
    prompt_template: str,
    glue_phrases: list[str] | None = None,
) -> dict[str, Any]:
    raw = Path(raw_md_path).read_text(encoding="utf-8")
    log.info("read {} bytes from {}", len(raw), raw_md_path)

    cleaned = clean_md(raw)
    normalized = normalize_formulas(cleaned)
    sections = parse_structure(normalized)
    log.info("parsed {} top-level section(s)", len(sections))

    parents, children = build_chunks(
        md=normalized,
        sections=sections,
        tokenizer=tokenizer,
        glue_phrases=glue_phrases or [],
        **chunking_kwargs,
    )
    log.info("built {} parent / {} child chunks", len(parents), len(children))

    children = enrich_with_context(
        children, llm=llm, prompt_template=prompt_template,
    )
    log.info("contextual enrichment done")

    formula_index = build_formula_index(children)
    log.info("formula index has {} entries", len(formula_index))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "parents.jsonl", "w", encoding="utf-8") as f:
        for p in parents:
            f.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")
    with open(out_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in children:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    with open(out_dir / "formula_index.json", "w", encoding="utf-8") as f:
        json.dump(formula_index, f, ensure_ascii=False, indent=2)

    return {
        "n_parents": len(parents),
        "n_chunks": len(children),
        "n_formulas": len(formula_index),
        "out_dir": str(out_dir),
    }
```

- [ ] **Step 4: Write `pipeline/__init__.py`**

```python
from microwave_rag.pipeline.ingest import run_ingest

__all__ = ["run_ingest"]
```

- [ ] **Step 5: Write `scripts/run_ingest.py`**

```python
from __future__ import annotations
import argparse
from pathlib import Path

from microwave_rag.utils import load_config, get_logger
from microwave_rag.utils.tokenizer import get_tokenizer
from microwave_rag.generation import OllamaClient
from microwave_rag.pipeline import run_ingest

log = get_logger("cli")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="raw .md path")
    ap.add_argument("--out", required=True, help="output dir")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--chunking", default="configs/chunking.yaml")
    ap.add_argument("--prompt", default="configs/prompts/chunk_context.txt")
    args = ap.parse_args()

    cfg = load_config(args.config, args.chunking)
    tk = get_tokenizer(cfg.tokenizer.hf_repo, cfg.tokenizer.cache_dir)
    llm = OllamaClient(host=cfg.llm.host, model_tag=cfg.llm.model_tag)

    prompt_template = Path(args.prompt).read_text(encoding="utf-8")

    summary = run_ingest(
        raw_md_path=Path(args.input),
        out_dir=Path(args.out),
        tokenizer=tk,
        llm=llm,
        chunking_kwargs=dict(
            target_tokens=cfg.chunking.target_tokens,
            max_tokens=cfg.chunking.max_tokens,
            min_tokens=cfg.chunking.min_tokens,
            overlap_sentences=cfg.chunking.overlap_sentences,
        ),
        prompt_template=prompt_template,
        glue_phrases=cfg.chunking.glue_phrases,
    )
    log.info("ingest summary: {}", summary)


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: Run smoke test**

Run: `pytest tests/test_ingest_smoke.py -v`
Expected: PASS, `parents.jsonl`, `chunks.jsonl`, `formula_index.json` all created.

- [ ] **Step 7: Run end-to-end on the fixture (with stub LLM via Python)**

Use the test fixture:
```bash
python -c "
from pathlib import Path
from microwave_rag.pipeline import run_ingest

class T:
    def encode(self, s, add_special_tokens=False): return list(range(len(s)))

class L:
    def generate(self, system, user, max_tokens, temperature): return 'stub'

print(run_ingest(
    raw_md_path=Path('tests/fixtures/tiny_chapter_raw.md'),
    out_dir=Path('data/processed/_smoke'),
    tokenizer=T(), llm=L(),
    chunking_kwargs=dict(target_tokens=80, max_tokens=200, min_tokens=10),
    prompt_template='{section_path}|{content}',
))
"
```
Expected: dict with `n_parents>=1`, `n_chunks>=1`.

- [ ] **Step 8: Commit**

```bash
git add src/microwave_rag/pipeline/ scripts/run_ingest.py tests/test_ingest_smoke.py
git commit -m "feat: end-to-end ingest pipeline with CLI script"
```

---

## Task 17: 不可切样本回归测试

**Files:**
- Create: `tests/fixtures/unbreakable_samples.json`
- Create: `tests/test_chunking_atoms.py`

设计：手工标注 ≥ 20 条「绝不能切开」的语义片段（公式块、推导链、表格、列表、跨段引用）。每条样本提供 `md` 与必须出现在同一 chunk 内的 `must_be_together` 子串列表。任何破坏即测试失败。本任务上线后是切块的 **回归门**。

- [ ] **Step 1: Create `tests/fixtures/unbreakable_samples.json`**

```json
[
  {
    "name": "display_formula_with_id",
    "md": "前文。\n\n$$\nZ_0 = \\sqrt{\\frac{L}{C}} \\tag{3-3}\n$$\n<!--formula-id:3-3-->\n\n后文。",
    "must_be_together": ["$$", "Z_0 = \\sqrt", "<!--formula-id:3-3-->"]
  },
  {
    "name": "align_environment",
    "md": "推导：\n\n\\begin{align}\nA &= B \\\\\nB &= C\n\\end{align}\n\n后文。",
    "must_be_together": ["\\begin{align}", "A &= B", "\\end{align}"]
  },
  {
    "name": "derivation_chain_因此",
    "md": "设 $V = V_0 e^{j\\omega t}$。代入电报方程可得波动方程。因此电压沿线传播。",
    "must_be_together": ["代入电报方程可得波动方程", "因此电压沿线传播"]
  },
  {
    "name": "derivation_chain_由此可得",
    "md": "已知 $\\beta = \\omega \\sqrt{LC}$。由此可得相速度 $v_p = 1/\\sqrt{LC}$。",
    "must_be_together": ["已知", "由此可得相速度"]
  },
  {
    "name": "derivation_chain_整理得",
    "md": "原方程为 $aX + bY = c$，整理得 $X = (c - bY)/a$。",
    "must_be_together": ["原方程为", "整理得"]
  },
  {
    "name": "table_atom",
    "md": "对比表：\n\n| 参量 | 含义 |\n|---|---|\n| Z0 | 特性阻抗 |\n| Γ | 反射系数 |\n\n以上为常用记号。",
    "must_be_together": ["| 参量 | 含义 |", "| Z0 | 特性阻抗 |", "| Γ | 反射系数 |"]
  },
  {
    "name": "ordered_list_atom",
    "md": "推导步骤：\n\n1. 写出方程\n2. 分离变量\n3. 求解通解\n\n依次进行。",
    "must_be_together": ["1. 写出方程", "2. 分离变量", "3. 求解通解"]
  },
  {
    "name": "formula_introduces_variable",
    "md": "定义反射系数 $\\Gamma = (Z_L - Z_0)/(Z_L + Z_0)$。其中 $Z_L$ 为负载阻抗。",
    "must_be_together": ["定义反射系数", "其中 $Z_L$"]
  },
  {
    "name": "代入式_reference",
    "md": "已得 $\\Gamma$ 表达式。代入式(3-5)即可写出驻波比 $\\rho = (1+|\\Gamma|)/(1-|\\Gamma|)$。",
    "must_be_together": ["已得 $\\Gamma$ 表达式", "代入式(3-5)即可写出驻波比"]
  },
  {
    "name": "并列推导_同理_类似地",
    "md": "对电压方程求解可得 $V = V^+ e^{-jkz} + V^- e^{jkz}$。同理对电流方程求解可得 $I = (V^+ e^{-jkz} - V^- e^{jkz})/Z_0$。",
    "must_be_together": ["对电压方程求解", "同理对电流方程求解"]
  },
  {
    "name": "formula_with_chinese_paren",
    "md": "$$\nP = V I^* \\quad （4-1）\n$$\n<!--formula-id:4-1-->",
    "must_be_together": ["$$", "P = V I^*", "<!--formula-id:4-1-->"]
  },
  {
    "name": "long_derivation_three_steps",
    "md": "设 $u(z,t) = U(z) e^{j\\omega t}$。代入波动方程得 $U'' + k^2 U = 0$。整理得通解为 $U(z) = A e^{-jkz} + B e^{jkz}$。",
    "must_be_together": ["代入波动方程得", "整理得通解为"]
  },
  {
    "name": "definition_then_assertion",
    "md": "定义品质因数 $Q = \\omega L/R$。注意到 $Q$ 越大，谐振峰越尖锐。",
    "must_be_together": ["定义品质因数", "注意到 $Q$ 越大"]
  },
  {
    "name": "formula_then_explanation",
    "md": "$$\n\\rho = \\frac{1+|\\Gamma|}{1-|\\Gamma|} \\tag{3-7}\n$$\n<!--formula-id:3-7-->\n\n其中 $\\rho \\geq 1$，等号当且仅当全匹配时成立。",
    "must_be_together": ["<!--formula-id:3-7-->", "其中 $\\rho \\geq 1$"]
  },
  {
    "name": "纯文本_短段",
    "md": "微波频段通常指 300 MHz 到 300 GHz 之间。在该频段电路尺寸与波长可比。",
    "must_be_together": ["微波频段通常指 300 MHz 到 300 GHz 之间", "在该频段电路尺寸与波长可比"]
  },
  {
    "name": "推导_由式",
    "md": "由式(3-1)代入(3-2)消去 $I$ 可得 $\\partial^2 V/\\partial z^2 = LC \\partial^2 V/\\partial t^2$。",
    "must_be_together": ["由式(3-1)代入(3-2)消去 $I$", "可得"]
  },
  {
    "name": "假设_引出",
    "md": "假设传输线无损耗，即 $R = G = 0$。则电报方程简化为波动方程。",
    "must_be_together": ["假设传输线无损耗", "则电报方程简化为波动方程"]
  },
  {
    "name": "短公式块紧邻文字",
    "md": "无损线满足 $R = 0$ 且 $G = 0$。",
    "must_be_together": ["无损线满足", "$R = 0$ 且 $G = 0$"]
  },
  {
    "name": "代入上式",
    "md": "已知波速 $v = 1/\\sqrt{LC}$。代入上式可得相位常数 $\\beta = \\omega/v$。",
    "must_be_together": ["已知波速", "代入上式可得相位常数"]
  },
  {
    "name": "综上_收尾",
    "md": "$\\Gamma$ 描述反射，$\\rho$ 描述驻波比。综上，二者通过 $\\rho = (1+|\\Gamma|)/(1-|\\Gamma|)$ 联系。",
    "must_be_together": ["综上，二者通过"]
  }
]
```

- [ ] **Step 2: Write the failing test `tests/test_chunking_atoms.py`**

```python
import json
from pathlib import Path
import pytest
from microwave_rag.chunking import parse_segments, split_into_chunks


class FakeTok:
    def encode(self, s, add_special_tokens=False):
        return list(range(len(s)))


GLUE = [
    "代入", "将式", "由此可得", "由此可知", "因此", "所以",
    "化简得", "整理得", "整理后", "不难看出", "同理", "类似地",
    "注意到", "观察到", "综上", "由式", "代入上式", "可得",
    "其中", "则",
]


@pytest.fixture(scope="module")
def samples(fixtures_dir: Path):
    return json.loads((fixtures_dir / "unbreakable_samples.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name,sample_idx", [
    pytest.param("placeholder", i, id=f"sample_{i}") for i in range(20)
])
def test_must_be_together_in_one_chunk(name, sample_idx, samples):
    sample = samples[sample_idx]
    segs = parse_segments(sample["md"])
    chunks = split_into_chunks(
        segs,
        tokenizer=FakeTok(),
        target_tokens=60,   # tight target to force splits where allowed
        max_tokens=400,
        min_tokens=10,
        glue_phrases=GLUE,
    )
    # Some chunk must contain ALL must_be_together substrings
    found = False
    for c in chunks:
        if all(s in c.text for s in sample["must_be_together"]):
            found = True
            break
    assert found, (
        f"Sample {sample['name']!r} broken across chunks. "
        f"Required: {sample['must_be_together']}. "
        f"Got chunks: {[c.text[:60] for c in chunks]}"
    )
```

- [ ] **Step 3: Run tests**

Run: `pytest tests/test_chunking_atoms.py -v`
Expected: 20/20 PASS. If any sample fails, **do not relax the test** — instead inspect the splitter logic / glue phrases / segment recognizer until all pass.

- [ ] **Step 4: Commit**

```bash
git add tests/fixtures/unbreakable_samples.json tests/test_chunking_atoms.py
git commit -m "test: 20 unbreakable samples as regression gate for chunking"
```

---

## Task 18: 全流水线集成 Smoke + 总验收

**Files:**
- Modify: `tests/test_ingest_smoke.py` (extend)

- [ ] **Step 1: Add an end-to-end check on `tiny_chapter_normalized.md`**

Append to `tests/test_ingest_smoke.py`:

```python
def test_ingest_on_normalized_fixture_emits_expected(tmp_path: Path, fixtures_dir: Path):
    raw = fixtures_dir / "tiny_chapter_normalized.md"

    class T:
        def encode(self, s, add_special_tokens=False): return list(range(len(s)))
    class L:
        def generate(self, system, user, max_tokens, temperature): return "summary"

    out = run_ingest(
        raw_md_path=raw,
        out_dir=tmp_path,
        tokenizer=T(),
        llm=L(),
        chunking_kwargs=dict(target_tokens=120, max_tokens=400, min_tokens=10),
        prompt_template="{section_path}|{content}",
    )
    # Every section in fixture should have a parent
    parents = [json.loads(l) for l in (tmp_path / "parents.jsonl").read_text(encoding="utf-8").splitlines()]
    titles = {p["section_path"][-1] for p in parents}
    assert "3.1.1 解的形式" in titles or "3.1 传输线方程" in titles
    assert "3.2 特性阻抗" in titles

    # Formula index should contain at least 3-1 and 3-3
    fmi = json.loads((tmp_path / "formula_index.json").read_text(encoding="utf-8"))
    assert "3-1" in fmi
    assert "3-3" in fmi
    assert fmi["3-1"]["chunk_id"].startswith("child.")
```

- [ ] **Step 2: Run full test suite**

Run: `pytest -v`
Expected: ALL PASS (excluding `-m integration` tests which need running services).

- [ ] **Step 3: Run integration tests with services up**

Verify Ollama and embedding/reranker services are running, then:

Run: `pytest -m integration -v`
Expected: PASS.

- [ ] **Step 4: Run real ingest on a tiny demo chapter**

Place a real cleaned chapter at `data/raw/demo_chapter.md`, then:

Run:
```bash
python scripts/run_ingest.py --input data/raw/demo_chapter.md --out data/processed/demo
```
Expected: log lines `built N parent / M child chunks`, `formula index has K entries`. Inspect `data/processed/demo/chunks.jsonl` — content should preserve all `$$` blocks intact.

- [ ] **Step 5: Manual sanity check (10 min, ungated)**

Open `data/processed/demo/chunks.jsonl` in an editor:
- Confirm no chunk starts with a glue word ("因此/所以/代入/…")
- Confirm every `$$` is paired
- Confirm every `formulas_contained` entry can be found in `formula_index.json`

- [ ] **Step 6: Commit**

```bash
git add tests/test_ingest_smoke.py
git commit -m "test: end-to-end ingest assertion on normalized fixture"
```

---

## 验收

完成本计划后，应满足：

- ✅ 三服务（Qdrant、bge-m3、bge-reranker-v2-m3）可通过 docker compose 启停；Ollama DeepSeek-R1-14B 可用
- ✅ `pytest -v` 全绿（含 18+ 个单元/集成测试，其中 20 条不可切样本用于回归）
- ✅ `python scripts/run_ingest.py` 能把任意一段教材原文跑成 `parents.jsonl + chunks.jsonl + formula_index.json`
- ✅ chunks.jsonl 字段与 spec §6.5 schema 一致
- ✅ 在不可切样本回归测试上 100% 通过

下一份计划应覆盖：**索引构建（Stage 3）+ 检索/重排/生成（Stage 4）+ 评估（Stage 5）**，把这份产出灌入 Qdrant + LightRAG，并通过 FastAPI 提供 `/query` 接口。
