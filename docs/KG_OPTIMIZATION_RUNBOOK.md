# 知识图谱抽取优化 Runbook

3 层优化管线，把单章质量从 B 级提升到 A+ 级。

## 架构

```
原 chunks
    │
    ▼
[Layer 1] domain-tuned 抽取
  - 6 个章节风格 few-shots (lightrag_zh_config.py)
  - STRONG_CONSTRAINTS 系统提示注入
  - 强制 7 类本体、统一公式编号格式
    │
    ▼
[原始 graphml + vdb] (data/processed/lightrag_storage_full_v2/)
    │
    ▼
[Layer 3] 规范化 (postprocess_graph.py)
  - 公式编号统一为 (X.Y.Z)
  - 节点合并 + 边合并
    │
    ▼
[Layer 2 Pass B] 元词过滤 (postprocess_graph.py 的一部分)
    │
    ▼
[Layer 2 Pass A] LLM 类型重分类 (llm_judge_types.py)
    │
    ▼
[Layer 2 Pass C] LLM dedup 提议 (llm_judge_dedup.py)
    │
    ▼
[最终 graphml] (data/processed/lightrag_storage_full_clean/)
```

## 前置依赖（每次运行前）

| 服务 | 验证命令 | 备注 |
|---|---|---|
| Ollama tunnel (11434) | `iwr http://localhost:11434/api/tags` | 含 qwen3:14b |
| Embedding (8001) | `iwr http://localhost:8001/healthz` | 仅 step 1 重抽取需要 |
| Qdrant | 不必要 | step 1 写到 nano-vdb |

## 完整运行步骤

### Step 1: 起服务（如果没起）

```powershell
# 终端 1 — SSH tunnel 到 AutoDL
ssh -N -T -L 11434:localhost:11434 autodl

# 终端 2 — embedding 服务
cd D:\projects\microwave-rag\services\embedding_server
$env:MODEL_NAME='BAAI/bge-m3'; $env:DEVICE='cpu'
$env:HF_HOME='D:\projects\microwave-rag\.cache\hf'
$env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'
uvicorn server:app --host 0.0.0.0 --port 8001
```

### Step 2: 用新 prompt 重跑全章抽取（~3.5h on AutoDL 4090）

```powershell
cd D:\projects\microwave-rag

# 新输出目录，不污染旧结果
$out = 'data\processed\lightrag_storage_full_v2'
Remove-Item -Recurse -Force $out -ErrorAction SilentlyContinue

$env:PYTHONIOENCODING = 'utf-8'
python -u scripts\05_build_lightrag.py `
    --chunks data\processed\_smoke\chunks.jsonl `
    --working-dir $out `
    --model qwen3:14b 2>&1 | Tee-Object -FilePath full_ingest_v2.log
```

**预期质量改善（vs v1）**：
- 类型本体不再漂移（应该零 UNKNOWN/other/其他）
- 公式编号 90%+ 用 (X.Y.Z) 格式
- 元词不再被作为实体抽取
- 速度调制 / 群聚等核心概念命名规范

### Step 3: Layer 3 + Layer 2 Pass B（30 秒，无 LLM）

```powershell
python scripts\postprocess_graph.py `
    --working-dir data\processed\lightrag_storage_full_v2 `
    --out-dir data\processed\lightrag_storage_full_step3
```

读 metric diff，确认：
- 公式编号节点数下降（合并）
- 9 个 meta 实体被删除
- 主组件覆盖率上升

### Step 4: Layer 2 Pass A — LLM 类型重分类（~3-5 min）

```powershell
python scripts\llm_judge_types.py `
    --working-dir data\processed\lightrag_storage_full_step3 `
    --out data\processed\type_patches.json `
    --concurrency 4
```

输出 `type_patches.json`，含每个 off-ontology 实体的新类型建议。
预期：v2 的 prompt 已经强约束，UNKNOWN/other 应该很少；这步主要兜底。

### Step 5: Layer 2 Pass C — LLM dedup 提议（~5-15 min，取决于 cluster 数量）

```powershell
python scripts\llm_judge_dedup.py `
    --working-dir data\processed\lightrag_storage_full_step3 `
    --out data\processed\merge_patches.json `
    --concurrency 4
```

输出 `merge_patches.json`，含建议的合并组。
日志末尾会打印前 8 个合并组示例，可肉眼校验质量。

### Step 6: 应用 LLM patches，得到最终图谱

```powershell
python scripts\postprocess_graph.py `
    --working-dir data\processed\lightrag_storage_full_v2 `
    --out-dir data\processed\lightrag_storage_full_clean `
    --type-patches data\processed\type_patches.json `
    --merge-patches data\processed\merge_patches.json
```

注意：input 用 v2（原始）而非 step3，因为 step3 已经做过 normalize+blacklist，
此 step6 会把所有 4 步操作合并应用一次（normalize + blacklist + types + merges）。

### Step 7: 可视化对比

```powershell
# 旧（v1）
python scripts\visualize_graph.py `
    --working-dir data\processed\lightrag_storage_full `
    --out graph_v1.html

# 新（优化版）
python scripts\visualize_graph.py `
    --working-dir data\processed\lightrag_storage_full_clean `
    --out graph_v2_clean.html

start graph_v1.html graph_v2_clean.html
```

## 预期质量指标对比

| 指标 | v1（当前 1285 节点）| v2 + cleanup 目标 |
|---|---|---|
| 节点总数 | 1285 | ~800-1000（去重后）|
| 边总数 | 1366 | 1500+（去重让边密度上升）|
| 主组件覆盖率 | 66.6% | 80%+ |
| 孤立节点比例 | 22.8% | <10% |
| 平均度 | 2.13 | 3.0+ |
| 公式命名一致性 | 3 种共存 | 单一 (X.Y.Z) 格式 |
| 类型本体漂移 | 12 类 | 7 类 |
| 元词噪声 hub | "方程" deg=21 | 已删除 |
| 重复实体簇 | 53 个"电子注"变体 | 合并到 5-10 个 |

## 故障排查

### Step 2 跑了一半 LLM 输出 markdown 表格 / 非元组格式

→ 重启 ollama 时 `OLLAMA_NUM_PARALLEL` 太高把 KV cache 撑满，导致 LLM 截断输出。
   降到 2，或重新跑 `ollama serve` 不带这个 env。

### Step 4/5 的 LLM judge 频繁 [bad json]

→ qwen3 偶尔忘了输出纯 JSON。可以：
   - 把 `--concurrency` 降到 2（减少干扰）
   - 重新跑 — 已有 patches 文件被覆盖前可手动检查

### Step 6 的合并产生了不合理结果

→ 检查 `merge_patches.json` 手动编辑后再 step 6。
   每组第一个名字是规范名（被保留的），其余是被合并的。

## 不重跑路线（如果 Step 2 不想等 3.5h）

如果 Step 2 重跑时间不可接受，跳过它直接在 v1 上做 Step 3-6：

```powershell
python scripts\postprocess_graph.py --working-dir data\processed\lightrag_storage_full --out-dir data\processed\lightrag_storage_full_step3
python scripts\llm_judge_types.py --working-dir data\processed\lightrag_storage_full_step3 --out data\processed\type_patches.json
python scripts\llm_judge_dedup.py --working-dir data\processed\lightrag_storage_full_step3 --out data\processed\merge_patches.json
python scripts\postprocess_graph.py --working-dir data\processed\lightrag_storage_full --out-dir data\processed\lightrag_storage_full_clean --type-patches data\processed\type_patches.json --merge-patches data\processed\merge_patches.json
```

这条路线只能拿到 60% 的优化效果（v1 已经被脏类型/命名漂移污染），但 30 分钟搞定。
