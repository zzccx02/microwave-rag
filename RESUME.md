# microwave-rag 项目状态快照与恢复指南

最后更新：2026-05-08

## 项目位置

```
D:\projects\microwave-rag\
```

git 分支：`feat/stage0-2`（无 remote，所有 commit 仅在本地）
最新 commit：`c38b750 feat: switch qwen2.5 to qwen3:14b with thinking-mode soft-switch`
单元测试：**172/172 passed**（`pytest -m "not integration"`）
集成测试：6 个 deselected（需要服务起来才跑）

## 整体架构

```
data/raw/第三章.md
    ↓ scripts/run_ingest.py（preprocessing → 切块 → contextual 增强 → 公式索引）
data/processed/<dir>/{chunks.jsonl, parents.jsonl, formula_index.json}
    ↓ scripts/03_build_vector.py / 04_build_bm25.py / 05_build_lightrag.py
[Qdrant dense+sparse] [BM25 pickle] [LightRAG graph storage]
    ↓ HybridRetriever (dense + sparse + graph) → RRF → bge-reranker
ContextBuilder（parent 回填 + 公式回填 + 章节排序）
    ↓ AnswerGenerator (deepseek-r1:14b / qwen3:14b 用户可选)
Citation extraction + Trace
    ↓ FastAPI /query → Streamlit UI（http://localhost:8501）
```

## 当前服务部署

| 服务 | 端口 | 设备 | 启动方式 |
|---|---|---|---|
| Qdrant | 6333 | docker | `docker compose up -d qdrant` |
| bge-m3 embedding | 8001 | **CPU**（host Python） | `scripts\start_embedding.ps1` |
| bge-reranker-v2-m3 | 8002 | **CPU**（host Python） | `scripts\start_reranker.ps1` |
| FastAPI `/query` | 8080 | host Python | `scripts\start_api.ps1`（需 `PROCESSED_DIR` env） |
| Streamlit UI | 8501 | host Python | `scripts\start_ui.ps1` |
| Ollama | 11434 | GPU | system tray 自动启动 |

**为什么 embedding/reranker 在 CPU**：5060 Ti 16GB 装不下 LLM(~9GB) + embedding(~2GB) + reranker(~1.5GB) + Windows 桌面渲染(~2GB)的连续显存——发生过 cudaMalloc 失败。embedding+reranker 走 CPU 让出 GPU 给 LLM。

## 启动 demo 的 5 步（5 个 PowerShell 窗口）

```powershell
# 窗口 1（任意 PowerShell）：起 qdrant
cd D:\projects\microwave-rag
docker compose up -d qdrant

# 窗口 2：embedding 服务
cd D:\projects\microwave-rag
powershell -ExecutionPolicy Bypass -File .\scripts\start_embedding.ps1

# 窗口 3：reranker 服务
cd D:\projects\microwave-rag
powershell -ExecutionPolicy Bypass -File .\scripts\start_reranker.ps1

# 窗口 4：FastAPI（需要先设 PROCESSED_DIR）
cd D:\projects\microwave-rag
$env:PROCESSED_DIR = "data\processed\_smoke"
$env:USE_GRAPH = "0"
powershell -ExecutionPolicy Bypass -File .\scripts\start_api.ps1

# 窗口 5：Streamlit
cd D:\projects\microwave-rag
powershell -ExecutionPolicy Bypass -File .\scripts\start_ui.ps1
```

浏览器打开 http://localhost:8501。第一次问问题时 ollama 会加载 deepseek-r1:14b 到 GPU（~15-20 秒），之后驻留 30 分钟（默认 keep_alive）。

## 模型配置

`configs/default.yaml` 里 `llm.available_models`：
- `deepseek-r1:14b`（默认）— 已拉，GPU 加载 ~9GB，~70 秒/问答（含 thinking）
- `qwen3:14b` — **未拉**，需手动按下面方法拉

UI 选 qwen3 时会显示"🧠 开启思考模式"开关：
- 关（默认）→ user message 末尾加 `/no_think` → 直答 ~10-15 秒
- 开 → user message 末尾加 `/think` → 思考模式 ~30-60 秒

## 待办事项

### 🟡 短期（你随时可做）

1. **拉 qwen3:14b**（4 条路径见下，推荐 ModelScope）
2. **演示 demo**——qwen3 拉好之后，对比 R1 vs qwen3 速度和质量
3. **释放 ollama 显存**：暂时不演示时跑 `Invoke-RestMethod http://localhost:11434/api/generate -Method Post -Body '{"model":"deepseek-r1:14b","keep_alive":0}' -ContentType "application/json"` 让模型卸载

### 🟢 中期（需要新会话推进）

4. **跑全书 ingest**：当前数据只有第三章 115 chunks。要让 demo 覆盖更多章节，把其他章的 mathpix .md 放到 `data/raw/`，跑 `python scripts/run_ingest.py --input <md> --out data/processed/<dir>` + `99_full_ingest.py` 灌索引
5. **LightRAG 知识图谱抽取**：6 小时夜间任务。`python scripts/05_build_lightrag.py --chunks data/processed/_smoke/chunks.jsonl`。跑完后 `USE_GRAPH=1` 启用图谱检索（多跳推理）
6. **重跑 ingest 用真 LLM 生成 contextual 摘要**：当前 `_smoke/chunks.jsonl` 的 `context_summary` 是 stub 字符串 `"summary"`（acceptance smoke 用 StubLLM 灌的），重跑会让检索质量提升

### 🔵 长期

7. **Plan C：评估系统**（spec §9）— 5 层评估集 + RAGAs + 6 维消融
8. **回答速度优化**：流式输出（SSE）让首字 3 秒内出现
9. **多教材联合检索**

## qwen3:14b 拉取方法（4 条路径）

按推荐顺序：

### 路径 1：ollama pull 多试几次

```powershell
ollama pull qwen3:14b
```

国内访问 ollama registry 时通时断。看到 `EOF` / `pulling manifest` 卡住就 Ctrl+C 等 1-2 分钟再试。layer 自动续传。

### 路径 2：ModelScope GGUF（**最稳，推荐**）

```powershell
pip install modelscope -i https://pypi.tuna.tsinghua.edu.cn/simple

modelscope download --model Qwen/Qwen3-14B-GGUF qwen3-14b-q4_k_m.gguf --local_dir D:\models

@'
FROM D:\models\qwen3-14b-q4_k_m.gguf
TEMPLATE """{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}
{{- range .Messages }}<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{ end }}<|im_start|>assistant
"""
PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"
'@ | Out-File -Encoding utf8 D:\models\qwen3-14b.Modelfile

ollama create qwen3:14b -f D:\models\qwen3-14b.Modelfile
```

### 路径 3：hf-mirror

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
$env:HF_HUB_ENABLE_HF_TRANSFER = "0"
hf download Qwen/Qwen3-14B-GGUF qwen3-14b-q4_k_m.gguf --local-dir D:\models
# 再走路径 2 的 Modelfile + ollama create
```

### 路径 4：第三方 ollama 反代（仅 demo 测试）

```powershell
$env:OLLAMA_HOST = "https://ollama.bili.lol"
ollama pull qwen3:14b
$env:OLLAMA_HOST = $null
```

⚠️ 反代有权重替换风险，生产不要用。

## 已实施的关键设计决策

| 决策 | 原因 |
|---|---|
| LLM 用 deepseek-r1:14b（不是 V4） | DeepSeek-V4 是 MoE 80GB+，5060 Ti 16GB 装不下 |
| embedding/reranker host 跑（不是 docker） | Windows GPU 透传配置麻烦 + 我们国内拉 docker images 很慢 |
| qdrant client API 用 query_points（不 search） | qdrant-client 1.17 删了 search() |
| transformers 锁 <5 | 5.8.0 有 `nn` 未导入 bug |
| torch CPU wheel 用 sjtu mirror | pytorch.org 国内 IncompleteRead |
| HF 模型权重从 hf-mirror.com 下到本地 cache | 启动脚本设了 HF_HUB_OFFLINE=1，离线模式不再 ping HF |

## 测试与文档

- `pytest -m "not integration"` — 172 个单元测试
- `pytest tests/test_chunking_atoms.py` — 20 个公式 + 推导链不可切样本回归
- `pytest -m integration` — 6 个集成测试（需服务起来）
- `docs/specs/2026-05-05-microwave-rag-design.md` — Spec v1.2
- `docs/superpowers/plans/2026-05-05-skeleton-preprocessing-chunking.md` — Stage 0-2 实施 plan
- `docs/superpowers/plans/2026-05-06-stage3-indexing.md` — Stage 3 索引 plan
- `docs/superpowers/plans/2026-05-08-stage4-retrieval-generation.md` — Stage 4 检索+生成 plan

## 在新 Claude Code 窗口续上工作

新窗口打开后，只需对 Claude 说：

> "继续 microwave-rag 项目。项目在 D:\projects\microwave-rag\。读 RESUME.md 了解状态，然后[你想做的事]"

Claude 会读 RESUME.md + 必要的 spec/plan 文档，在 ~5 分钟内进入工作状态。

如果你只想跑 demo（不再写代码），按上面"启动 demo 的 5 步"操作即可，不需要 Claude。
