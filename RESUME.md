# microwave-rag 项目状态快照与恢复指南

最后更新：2026-05-08

## 项目位置

```
D:\projects\microwave-rag\
```

git 分支：`feat/stage0-2`（无 remote，所有 commit 仅在本地）
最新 commit：`c38b750 feat: switch qwen2.5 to qwen3:14b with thinking-mode soft-switch`（之后还有 RESUME / 启动脚本相关本地改动）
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
| Ollama | 11434 | GPU（三模式见下） | 本地：托盘自启；远程：`scripts\start_ollama_tunnel.ps1` |
| **🚀 一键启动全部** | — | — | **`scripts\start_all.ps1`** |

**为什么 embedding/reranker 在 CPU**：5060 Ti 16GB 装不下 LLM(~9GB) + embedding(~2GB) + reranker(~1.5GB) + Windows 桌面渲染(~2GB)的连续显存——发生过 cudaMalloc 失败。embedding+reranker 走 CPU 让出 GPU 给 LLM。

## 模式选择：Ollama 跑在哪

| 模式 | 触发 | Ollama 位置 | 适用场景 |
|---|---|---|---|
| **本地 GPU** | 不设 `SSH_HOST` | 本机系统托盘 ollama（11434） | 显存够 / 简单测试 |
| **LAN 远程** | `$env:SSH_HOST = "gpu"` | 同 LAN 的 GPU 工作站（需自配 `~/.ssh/config` 别名） | 自有 GPU 服务器 |
| **AutoDL 远程**（**推荐**） | `$env:SSH_HOST = "autodl"` | AutoDL 租用实例 | 本地显存吃紧 / 正式演示 |

**为什么推荐 AutoDL**：5060 Ti 16GB 顶不动 R1+embedding+reranker 同时驻留，长期会撞 cudaMalloc 失败；AutoDL RTX 4090 24GB 关机不计算费，按演示节奏 ¥4/天即可。详见末尾"AutoDL 首次配置 checklist"。

## 启动 demo（一条命令）

```powershell
cd D:\projects\microwave-rag

# 选模式（不设 = 本地）
$env:SSH_HOST = "autodl"

# 起所有服务（自动开 5 个窗口 + 浏览器）
powershell -ExecutionPolicy Bypass -File .\scripts\start_all.ps1
```

`start_all.ps1` 做的事：
1. Pre-check：远程模式下先 `ssh $SSH_HOST "echo ok"`，不通直接退出报错
2. `docker compose up -d qdrant`（后台容器）
3. 开 5 个 PowerShell 窗口（标题 `ollama-tunnel` / `embedding` / `reranker` / `fastapi` / `streamlit`）
4. 顺序等端口就绪（11434/8001/8002/6333/8080/8501），打绿色 `[READY]` 或红色 `[TIMEOUT]`
5. 自动打开浏览器到 http://localhost:8501

总耗时约 2-3 分钟（首次 embedding/reranker 模型加载占 60 秒，后续冷启动更快）。

### 关闭

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\stop_all.ps1
```

按窗口标题关掉 5 个服务窗口 + `docker compose stop qdrant`。**AutoDL 实例不会自动关机**——记得去 https://www.autodl.com 控制台点"关机"省钱。

### 桌面快捷方式（一次性）

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\create_shortcut.ps1
```

会在桌面生成"microwave-rag (AutoDL)"快捷方式。之后双击就完事，连 PowerShell 都不用打开。

### 手动 6 窗口启动（fallback，调试用）

仅当 `start_all.ps1` 排查问题时用：

```powershell
# 窗口 0（远程模式）：SSH 隧道
$env:SSH_HOST = "autodl"
powershell -ExecutionPolicy Bypass -File .\scripts\start_ollama_tunnel.ps1

# 窗口 1：qdrant
docker compose up -d qdrant

# 窗口 2：embedding
powershell -ExecutionPolicy Bypass -File .\scripts\start_embedding.ps1

# 窗口 3：reranker
powershell -ExecutionPolicy Bypass -File .\scripts\start_reranker.ps1

# 窗口 4：FastAPI
$env:PROCESSED_DIR = "data\processed\_smoke"
$env:USE_GRAPH = "0"
powershell -ExecutionPolicy Bypass -File .\scripts\start_api.ps1

# 窗口 5：Streamlit
powershell -ExecutionPolicy Bypass -File .\scripts\start_ui.ps1
```

## 模型配置

`configs/default.yaml` 里 `llm.available_models`：
- `deepseek-r1:14b`（默认）— GPU 加载 ~9GB
  - 本地 5060 Ti：~70 秒/问答（含 thinking）
  - AutoDL RTX 4090：~10-15 秒/问答
- `qwen3:14b` — 拉取方法见末尾"qwen3:14b 拉取方法"

UI 选 qwen3 时显示"🧠 开启思考模式"开关：
- 关（默认）→ user message 末尾加 `/no_think` → 直答 ~10-15 秒
- 开 → user message 末尾加 `/think` → 思考模式 ~30-60 秒

## AutoDL 首次配置 checklist

只在初次租实例 / 实例释放后重租时跑一次，之后开关机不重复。

### 1. 租实例

- 网址：https://www.autodl.com，实名认证 + 充值（首次 ¥30 够）
- 算力市场选：**RTX 4090 24GB** + **PyTorch 2.x / Python 3.10 / CUDA 12.x** 镜像 + **数据盘扩到 50GB**
- 付费方式：按量计费

### 2. 推机器 2 公钥到实例

实例首次 ssh 用页面上的密码登录一次，把机器 2 的公钥放进 authorized_keys：

```powershell
# 机器 2
type $env:USERPROFILE\.ssh\id_ed25519.pub
# 复制整行
```
AutoDL 终端：
```bash
mkdir -p ~/.ssh && chmod 700 ~/.ssh
echo '<贴入刚才复制的公钥行>' >> ~/.ssh/authorized_keys
chmod 600 ~/.ssh/authorized_keys
```

### 3. 写机器 2 的 ssh config

```powershell
# 把 AutoDL 实例页面给的 SSH 命令贴进单引号
$ssh_cmd = 'ssh -p 35662 root@connect.westd.seetacloud.com'

if ($ssh_cmd -match 'ssh\s+-p\s+(\d+)\s+(\S+)@(\S+)') {
    New-Item -ItemType Directory -Force -Path "$env:USERPROFILE\.ssh" | Out-Null
    @"

Host autodl
    HostName $($matches[3])
    User $($matches[2])
    Port $($matches[1])
    IdentityFile ~/.ssh/id_ed25519
    ServerAliveInterval 30
    ServerAliveCountMax 3
"@ | Add-Content -Encoding ascii -Path "$env:USERPROFILE\.ssh\config"
}

# 验证
ssh autodl "echo ok && hostname"
```

### 4. 实例里装 Ollama + 拉模型

AutoDL 终端：
```bash
# 装 ollama（出网慢就先 source /etc/network_turbo）
curl -fsSL https://ollama.com/install.sh | sh

# 模型放数据盘（关键，否则系统盘装不下）
mkdir -p /root/autodl-tmp/ollama-models
echo 'export OLLAMA_MODELS=/root/autodl-tmp/ollama-models' >> ~/.bashrc

# 自启 ollama（容器无 systemd）
cat >> ~/.bashrc <<'EOF'
if ! pgrep -x ollama > /dev/null; then
    export OLLAMA_MODELS=/root/autodl-tmp/ollama-models
    nohup ollama serve > /root/ollama.log 2>&1 &
    sleep 2
fi
EOF
source ~/.bashrc

# 拉模型（ollama pull 在 AutoDL 上会 TLS timeout，走 hf-mirror + hf_transfer）
pip install -U "huggingface_hub[hf_transfer]" -i https://pypi.tuna.tsinghua.edu.cn/simple
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_ENABLE_HF_TRANSFER=1

mkdir -p /root/autodl-tmp/gguf
huggingface-cli download \
  unsloth/DeepSeek-R1-Distill-Qwen-14B-GGUF \
  DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf \
  --local-dir /root/autodl-tmp/gguf --local-dir-use-symlinks False

# 注册到 ollama
cat > /root/autodl-tmp/gguf/deepseek-r1.Modelfile <<'EOF'
FROM /root/autodl-tmp/gguf/DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf
PARAMETER temperature 0.6
PARAMETER num_ctx 8192
EOF
ollama create deepseek-r1:14b -f /root/autodl-tmp/gguf/deepseek-r1.Modelfile
ollama list  # 确认 deepseek-r1:14b 在
```

qwen3:14b 同样姿势（见"qwen3:14b 拉取方法"路径 2，但 repo 名换 `Qwen/Qwen3-14B-GGUF`）。

### 5. 关机省钱

实例页面"关机"按钮——计算费用清零，数据盘 ¥0.5/天保留。下次开机后 ollama 会因 ~/.bashrc 自启，机器 2 起隧道直接连得上。

## 待办事项

### 🟡 短期（你随时可做）

1. **AutoDL 上拉 qwen3:14b**（用 hf-mirror 路径，模型放 `/root/autodl-tmp/gguf/`）
2. **演示对比**：R1 vs qwen3 在 AutoDL 4090 上的速度和质量

### 🟢 中期（需要新会话推进）

3. **跑全书 ingest**：当前数据只有第三章 115 chunks。要让 demo 覆盖更多章节，把其他章的 mathpix .md 放到 `data/raw/`，跑 `python scripts/run_ingest.py --input <md> --out data/processed/<dir>` + `99_full_ingest.py` 灌索引
4. **LightRAG 知识图谱抽取**：6 小时夜间任务。`python scripts/05_build_lightrag.py --chunks data/processed/_smoke/chunks.jsonl`。跑完后 `USE_GRAPH=1` 启用图谱检索（多跳推理）
5. **重跑 ingest 用真 LLM 生成 contextual 摘要**：当前 `_smoke/chunks.jsonl` 的 `context_summary` 是 stub `"summary"`（acceptance smoke 用 StubLLM 灌的），重跑会让检索质量提升

### 🔵 长期

6. **Plan C：评估系统**（spec §9）— 5 层评估集 + RAGAs + 6 维消融
7. **回答速度优化**：流式输出（SSE）让首字 3 秒内出现
8. **多教材联合检索**

## qwen3:14b 拉取方法（4 条路径）

按推荐顺序：

### 路径 1（**AutoDL 上推荐**）：hf-mirror + hf_transfer 多线程

```bash
# AutoDL 实例终端
pip install -U "huggingface_hub[hf_transfer]" -i https://pypi.tuna.tsinghua.edu.cn/simple
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_ENABLE_HF_TRANSFER=1

huggingface-cli download \
  Qwen/Qwen3-14B-GGUF \
  qwen3-14b-q4_k_m.gguf \
  --local-dir /root/autodl-tmp/gguf --local-dir-use-symlinks False

cat > /root/autodl-tmp/gguf/qwen3.Modelfile <<'EOF'
FROM /root/autodl-tmp/gguf/qwen3-14b-q4_k_m.gguf
TEMPLATE """{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{- range .Messages }}<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{ end }}<|im_start|>assistant
"""
PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"
EOF

ollama create qwen3:14b -f /root/autodl-tmp/gguf/qwen3.Modelfile
```

### 路径 2：ModelScope（**本地推荐**）

```powershell
pip install modelscope -i https://pypi.tuna.tsinghua.edu.cn/simple

modelscope download --model Qwen/Qwen3-14B-GGUF qwen3-14b-q4_k_m.gguf --local_dir D:\models

# 同路径 1 的 Modelfile + ollama create
```

### 路径 3：ollama pull 多试几次（**仅本地，AutoDL 上 TLS timeout**）

```powershell
ollama pull qwen3:14b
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
| **推荐 AutoDL 而非本地 GPU** | 5060 Ti 16GB 顶不动 R1+embedding+reranker 三服务同驻；AutoDL 4090 关机不计费，¥4/天 |
| AutoDL 上 ollama pull 走不通 | registry.ollama.ai TLS handshake timeout；改走 hf-mirror + hf_transfer |
| AutoDL 模型放 /root/autodl-tmp/ | 系统盘 25GB 装不下两个 14B 模型；数据盘 50GB 富余 |
| embedding/reranker host 跑（不是 docker） | Windows GPU 透传配置麻烦 + 国内拉 docker images 慢 |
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

如果你只想跑 demo（不再写代码）：
- AutoDL 实例已经配好的话 → 双击桌面"microwave-rag (AutoDL)"快捷方式
- 或 PowerShell：`cd D:\projects\microwave-rag; $env:SSH_HOST="autodl"; powershell -ExecutionPolicy Bypass -File .\scripts\start_all.ps1`

不需要 Claude 介入。
