# 微波电子学教材 RAG 问答系统 — 设计文档

| 字段 | 值 |
|---|---|
| 文档版本 | v1.2 |
| 日期 | 2026-05-05 |
| 状态 | Draft（待评审） |
| 适用范围 | 单本中文微波电子学教材（约 700–800 页）的本地 RAG 问答系统，先做章节级 Demo，再扩到全书 |

---

## 1. 项目背景与目标

### 1.1 背景

研究/答辩级 RAG 项目。语料为单本《微波电子学》中文教材，已通过 mathpix 转换为 markdown。教材特点：

- 公式密集，连续推导多
- 概念跨章节互引（如阻抗 → 反射系数 → 驻波比 → 史密斯圆图）
- 公式之间通过编号 `(2-15)` 形式互引
- mathpix 输出存在 OCR 噪声（公式分页断裂、`$` 配对错误、表格漂移、希腊字母漏识别）

### 1.2 总目标

构建一个**全本地部署**的中文 RAG 问答系统，能就教材内容回答**定义、公式记忆、推导、跨章节综合、应用计算**五类问题，并提供章节级原文引用。

### 1.3 子目标

1. **语义完整性**：切块过程不破坏公式块和推导链
2. **多路检索融合**：dense + sparse + LightRAG 图谱 + reranker
3. **精准溯源**：返回答案时附「章节路径 + 原文片段」级引用
4. **可重复评估**：评估集 + RAGAs + 人工评分 + 消融实验
5. **隐私可控**：数据与模型不出本机

### 1.4 非目标（本期不做）

- 多用户、权限、SSO
- 云上部署、Kubernetes
- 多教材联合检索
- 图表/示意图的多模态理解（mathpix 已丢失）
- 微调任何模型

---

## 2. 关键假设与约束

| 项 | 取值 | 说明 |
|---|---|---|
| 显卡 | RTX 5060 Ti 16GB（GDDR7） | 单卡，本地工作站 |
| 教材 | 单本中文微波电子学，约 700–800 页 | 已 mathpix→md |
| 用户 | 单用户 | 本期不做权限 |
| 部署 | docker-compose（本地） | qdrant + ollama + 自建 embedding/reranker 服务 |
| 工程交付 | Demo 前端 + FastAPI + 实验报告 | 服务于答辩 |
| Demo 范围 | 教材 2–3 章 | 优先打通流水线，再扩全书 |

---

## 3. 系统架构

### 3.1 总体架构图

```
┌─────────── 离线建库（Ingest）───────────┐
PDF ─mathpix→ raw.md
        │
        ▼
[1] MD 清洗 / 公式标准化 / 章节树解析
        │
        ▼
[2] 公式感知切块 ─→ parent / child chunk
        │
        ▼
[3a] Contextual 增强（每块加章节上下文摘要）
        │
   ┌────┴───────────────────────┐
[3b] bge-m3 双向量嵌入        [3c] LightRAG 图谱抽取
   ↓                              ↓
Qdrant (dense+sparse)           LightRAG 知识图谱
+ BM25 (jieba)                  + 公式编号反向索引
└──────────────────────────────────────────┘

┌─────────── 在线问答（Query）────────────┐
Query
 ├─→ dense (top30)
 ├─→ sparse / BM25 (top30)        ──┐
 └─→ LightRAG dual-level (top20) ──┼─→ RRF 融合
                                   ┘     │
                                         ▼
                              bge-reranker-v2-m3 → top 6–8
                                         │
                                         ▼
                  parent 回填 + 公式回填（按编号） + 章节路径
                                         │
                                         ▼
                       DeepSeek-R1-14B (Ollama) 生成 + LaTeX 公式
                                         │
                                         ▼
                       答案 + 章节级原文引用 + trace
└──────────────────────────────────────────┘
```

### 3.2 模块划分

| 模块 | 职责 | 关键依赖 |
|---|---|---|
| `preprocessing` | mathpix 输出清洗、公式标准化、章节树构建 | regex, markdown-it-py |
| `chunking` | 公式感知切块、parent/child、contextual enrich、公式编号反向索引 | transformers（Qwen2.5 tokenizer，R1-14B 走 Qwen 蒸馏）、jieba |
| `indexing` | 三类索引构建：Qdrant 双向量、BM25、LightRAG 图谱 | qdrant-client, lightrag, FlagEmbedding |
| `retrieval` | 三路召回 + RRF + reranker | 同上 |
| `generation` | Ollama 调用、上下文拼装、引用溯源 | ollama-python |
| `evaluation` | 检索指标、RAGAs、人工评估、消融跑批 | ragas, pandas |
| `app` | FastAPI 后端 + Streamlit 前端 | fastapi, streamlit, katex (前端) |

---

## 4. 技术栈选型

### 4.1 模型选择

**所有大模型角色（生成 / 抽取 / Contextual 摘要）统一使用 DeepSeek-R1-14B**（Ollama tag `deepseek-r1:14b`，对应 HuggingFace `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B`），避免多模型混用引入的语义漂移与 prompt 适配成本。Demo 与全书阶段使用同一模型，仅索引规模与评估集扩展。

| 角色 | 模型 | 显存预算 |
|---|---|---|
| 生成 LLM | DeepSeek-R1-14B（Q4_K_M, Ollama tag `deepseek-r1:14b`） | ≈9GB |
| 抽取 LLM（LightRAG + contextual） | DeepSeek-R1-14B（同实例，离线批跑） | 同上 |
| Embedding | **bge-m3**（独立 FastAPI 服务） | ≈2.5GB |
| Reranker | bge-reranker-v2-m3（独立服务） | ≈2GB |

**显存编排策略**（关键，针对 5060 Ti 16GB）：

- **常态**：DeepSeek-R1-14B Q4_K_M ≈ 9GB + KV cache（8K context）≈ 2GB + embedding 2.5GB + reranker 2GB ≈ **15.5GB**，刚好装下；建议把 embedding 或 reranker 任一移至 CPU 留出 ~2GB 应对碎片。
- **常态（推荐）**：LLM + embedding 驻 GPU（13.5GB），reranker 走 CPU（仅 ~50 候选打分，几百毫秒可接受）；ingest 阶段同样配置。
- 通过 Ollama `keep_alive` 与 docker compose `--profile` 控制三模型的 GPU 占用切换。
- **量化降级预案**：若 KV cache 在长上下文下溢出，降级为 Q4_0 或减小生成上下文窗口至 6K。

> ⚠️ **R1 reasoning token 注意事项**：DeepSeek-R1 系列为推理模型，输出会以 `<think>...</think>` 开头。生成阶段是优势（推导题更稳）；utility 阶段（contextual 摘要、LightRAG 实体抽取）需要在 prompt 中要求"直接输出，无需思考过程"，并在客户端 post-process 剥掉残留的 `<think>` 段。`OllamaClient` 必须封装这一处理。

### 4.2 基础设施

| 组件 | 选型 | 选型理由 |
|---|---|---|
| LLM 推理 | Ollama | 本地部署成熟、模型管理方便 |
| 向量库 | Qdrant（docker） | 原生支持 dense + sparse 混合检索 |
| 稀疏索引 | 自建 BM25（jieba 中文分词） | 公式 token 整段保留不分词 |
| 图谱 RAG | LightRAG | 已有调研基础，dual-level retrieval 适合教材 |
| 嵌入服务 | FastAPI + FlagEmbedding | 自建以充分利用 bge-m3 的 dense+sparse+colbert 三向量 |
| Reranker 服务 | FastAPI + FlagEmbedding | 同上 |
| 后端 | FastAPI | 标准选择 |
| 前端 | Streamlit（Demo） | 答辩演示足够；后期可换 Next.js |
| 配置 | YAML + pydantic-settings | 切块/检索参数热替换 |
| 追踪 | loguru + 自留 trace | 调参必看 |
| 测试 | pytest | — |

### 4.3 不选某些方案的原因

- **不用 Ollama 跑 embedding**：Ollama 对 bge-m3 的 sparse / colbert 多向量支持不完整，会丢检索能力。
- **不用 Chroma**：dense+sparse 混合检索原生性弱于 Qdrant。
- **不用 LangChain 默认 `RecursiveCharacterTextSplitter`**：会切穿公式块，不满足核心需求。

---

## 5. 数据预处理设计

### 5.1 mathpix 输出常见噪声（待清洗）

| 噪声类型 | 表现 | 处理 |
|---|---|---|
| `$` 配对错误 | `$E = mc^2` 缺尾 | 正则修复 + 单元测试 |
| 跨页公式断裂 | `$$` 被分到两段 | 合并相邻 md 段并重新闭合 |
| 表格断裂 | 表头与表体分页 | 按上下文合并 |
| 希腊字母漏识别 | `$\beta$` 被识为 `\$$` 或 `B` | 维护映射表，半自动修复 |
| 上下标错位 | `Z_0` → `Z0` | 抽样人工校正 |
| 公式编号漂移 | `(2-15)` 被识为正文 | 正则识别后归一为统一格式 `[FORMULA_REF: 2-15]` |

### 5.2 清洗流水线

```
raw.md
  → md_cleaner.py（基础正则修复）
  → formula_normalizer.py（统一公式分隔符与编号）
  → structure_parser.py（基于 #/##/### 构建章节树）
  → interim/clean.md + structure_tree.json
```

**章节树 schema**：

```json
{
  "id": "ch3.sec2.sub1",
  "title": "传输线方程的解",
  "level": 3,
  "path": ["第3章 传输线", "3.2 传输线方程", "3.2.1 解的形式"],
  "char_range": [12345, 18234],
  "children": [...]
}
```

### 5.3 验收标准

- 抽样 30 处公式，OCR 错误率 < 3%
- 章节树覆盖全文（叶节点字符数之和 ≈ 全文字符数 ± 1%）

---

## 6. 切块策略（核心模块）

### 6.1 设计原则

1. **公式块不可分**：`$$...$$` / `\begin{equation}...\end{equation}` / `\begin{align}...\end{align}` 整块作为原子。
2. **推导链不可破**：连接句（"代入"、"由此可得"、"因此"…）作为弱边界，禁止在其前断开。
3. **章节边界优先**：先按章节硬切，再在章节内做细粒度切分。
4. **保留可追溯性**：每个 chunk 携带章节路径 + 原文 char 区间。
5. **Parent-child 解耦**：检索粒度（child）与生成粒度（parent）分离。

### 6.2 算法：两遍切分

**第一遍 — 结构硬切**

按章节树切到「最深叶子小节」粒度，得到 **parent chunk**：仅供生成阶段回填上下文，不参与检索。

**第二遍 — 小节内语义切分**

输入：parent chunk
输出：若干 **child chunk**

参数：
- `target_tokens = 800`
- `min_tokens = 400`
- `max_tokens = 1500`
- `overlap_sentences = 1`
- `tokenizer = Qwen2.5 tokenizer`（与 R1-14B 蒸馏底模一致，HF repo 为 `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B`）

算法：

```
1. 解析 parent chunk 为 segment 序列：
   [text_seg | formula_atom | table_atom | list_atom]
   其中 formula_atom 包含「引导句 + 公式 + 紧跟解释句」三件套

2. 初始化 current_chunk = []，current_tokens = 0

3. 顺序消费 segment：
   - 若 segment 是 atom：必整体加入；
       超出 max_tokens 时强制切（不应发生，监控告警）
   - 若 segment 是 text：按句切；遇到推导粘连词（"代入/由此/因此/所以/化简/整理得/不难看出"）
       的句子，与前一句绑定不分开

4. 当 current_tokens >= target_tokens 且当前位置不是弱边界：
   - 输出 chunk
   - 携带 overlap_sentences 个句子 + 上一块包含的所有公式编号清单 进入下一 chunk

5. 末段不足 min_tokens 时，并入前一 chunk
```

**推导粘连词词表**（可在 yaml 中扩展）：

```
代入, 将式, 由 (.+) 得, 由此可得, 由此可知, 因此, 所以,
化简得, 整理得, 整理后, 不难看出, 同理, 类似地, 注意到,
观察到, 综上, 由 (.+) 式, 设, 令, 记, 定义
```

### 6.3 Chunk 增强（contextual retrieval）

每个 child chunk 入库前，调用 LLM 生成 50–100 字 context 摘要（仅参与 embed，不在生成时显示）：

> "本段属于第 3 章 3.2.1 节『传输线方程的解』，承接前文电报方程的推导，主要给出无损线特例下的行波解，引用了式 (3-12) 与 (3-13)。"

实测（Anthropic 公开数据）：召回率提升 ~35%；中文理工教材增益更大。

### 6.4 公式编号反向索引

预扫全文构建：

```json
{
  "(2-15)": {"chunk_id": "ch2.sec3.chunk7", "parent_id": "ch2.sec3"},
  "(3-12)": {"chunk_id": "ch3.sec2.chunk2", "parent_id": "ch3.sec2"},
  ...
}
```

检索时若上下文引用了未在 top-k 中的公式编号，强制把对应 chunk 拉入上下文（限 2 条）。

### 6.5 Chunk Schema

```json
{
  "id": "ch3.sec2.sub1.chunk2",
  "type": "child",
  "parent_id": "ch3.sec2.sub1",
  "section_path": ["第3章 传输线", "3.2 传输线方程", "3.2.1 解的形式"],
  "content": "...原文...",
  "context_summary": "...50-100字...",
  "formulas_contained": ["(3-12)", "(3-13)"],
  "formulas_referenced": ["(2-15)"],
  "char_range": [13456, 14122],
  "token_count": 812,
  "neighbors": {"prev": "...chunk1", "next": "...chunk3"}
}
```

### 6.6 验收标准

- 手工标注 20 个「不可切样本」（含公式 + 推导链）的回归测试 100% 通过
- chunk token 长度分布：均值 700–900，95 分位 < 1500
- 公式块完整性：所有 `$$` 必成对出现，跨 chunk 不分裂

---

## 7. 索引设计

### 7.1 三索引并行

| 索引 | 存储 | 用途 |
|---|---|---|
| Dense 向量索引 | Qdrant collection (cosine, dim=1024) | 语义召回 |
| Sparse 向量索引 | Qdrant sparse vector | 关键词召回（bge-m3 sparse 输出） |
| BM25 索引 | 内存 / pickle | 兜底关键词召回（中文 jieba 分词） |
| LightRAG 图谱 | LightRAG 默认存储（KV + 图） | 跨章节多跳推理 |
| 公式反向索引 | json / sqlite | 公式编号 → chunk_id |

### 7.2 LightRAG 定制

**实体类型**（替换默认通用类型）：

```
[物理量, 电路元件, 公式编号, 数学符号, 物理现象, 方法/技术, 单位]
```

**关系类型**：

```
[推导自, 等价于, 特例为, 反例为, 构成, 用于求解, 是...的近似, 在...条件下成立]
```

定制 prompt 路径：`configs/prompts/lightrag_entity_zh.txt`、`lightrag_relation_zh.txt`。

抽取使用本地 DeepSeek-R1-14B（Q4_K_M），离线批跑，预计 700 页约 4–8 小时（视 chunk 数与并发度）。

---

## 8. 检索与生成

### 8.1 三路召回 + RRF

| 路 | top-k | 权重（RRF k=60） |
|---|---|---|
| Dense (bge-m3 dense) | 30 | 1.0 |
| Sparse (bge-m3 sparse + BM25 取并) | 30 | 0.8 |
| LightRAG dual-level | 20 | 0.6 |

RRF 公式：`score(d) = Σ_i w_i / (k + rank_i(d))`

去重后取 top 50 → 进入 reranker。

### 8.2 Reranker

- 模型：bge-reranker-v2-m3
- 输入：(query, chunk.content + chunk.context_summary) 对
- 输出：top 6–8

### 8.3 上下文构造

按以下顺序：

1. 取 top 6–8 child chunks
2. 对每个 child，若同 parent 的兄弟未被选中且 token 预算允许，回填其 parent
3. 扫描所选上下文中的公式引用编号，缺失编号通过反向索引补入对应 chunk（最多 2 条）
4. 按章节顺序排序（保留推导逻辑）
5. 总 token 上限 8K（为 LLM 留 2K 输出空间）

### 8.4 生成 Prompt（中文，简版）

```
你是微波电子学教材问答助手。仅基于"参考资料"回答用户问题。
要求：
1. 公式严格使用 LaTeX 原样输出，不得改写或简化
2. 给出回答时标注引用，格式：[出处: 第X章 X.Y.Z 节]
3. 若资料不足以回答，明确说"教材中未直接给出"
4. 推导题需保留连贯逻辑，可分步骤

参考资料：
{contexts with section paths}

问题：{query}

回答：
```

### 8.5 引用溯源

每个回答返回结构：

```json
{
  "answer": "...",
  "citations": [
    {
      "section_path": ["第3章 传输线", "3.2 ..."],
      "chunk_id": "...",
      "char_range": [...],
      "snippet": "原文片段（高亮 ±50 字符上下文）"
    }
  ],
  "trace": {
    "retrieval": {...},
    "rerank_scores": {...},
    "context_tokens": ...
  }
}
```

---

## 9. 评估方案

### 9.1 评估集分层

| 层 | 类型 | 题数（Demo / 全书） | 构造方式 |
|---|---|---|---|
| L1 | 定义题 | 10 / 30 | 手工 + LLM 候选 + 人工复核 |
| L2 | 公式记忆题 | 10 / 30 | 同上 |
| L3 | 单步推导题 | 10 / 30 | 同上 |
| L4 | 跨章节综合题 | 5 / 30 | 必须人工出题 |
| L5 | 应用计算题 | 5 / 20 | 必须人工出题 |

每题包含：query / golden_chunks / golden_answer / 评分点。

### 9.2 检索指标

- Hit@{1, 3, 5, 10}
- MRR@10
- nDCG@10

### 9.3 生成指标

- RAGAs：faithfulness / answer_relevancy / context_precision / context_recall
- 人工 5 分制：正确性 / 完整性 / **公式准确性**（独立维度）/ 引用正确性

### 9.4 消融实验（论文必备）

| 维度 | 对比组 |
|---|---|
| 切块 | naive char-split / recursive / **formula-aware** |
| 检索 | dense only / +sparse / +LightRAG / full hybrid |
| 上下文增强 | ±contextual enrichment |
| 重排 | ±reranker |
| LLM 量化精度 | Q4_K_M / Q5_K_M / Q8_0（同一 DeepSeek-R1-14B） |
| 生成上下文窗口 | 4K / 8K / 12K |
| 生成上下文 | child only / +parent 回填 / +公式回填 |

### 9.5 验收门槛

- Demo 阶段：Hit@5 ≥ 0.80，faithfulness ≥ 0.75
- 全书阶段：Hit@5 ≥ 0.85，faithfulness ≥ 0.80

---

## 10. 项目结构

```
microwave-rag/
├── README.md
├── pyproject.toml
├── .env.example
├── docker-compose.yml
│
├── configs/
│   ├── default.yaml
│   ├── chunking.yaml
│   ├── retrieval.yaml
│   └── prompts/
│       ├── lightrag_entity_zh.txt
│       ├── lightrag_relation_zh.txt
│       ├── chunk_context.txt
│       └── qa_system.txt
│
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   │   ├── chunks.jsonl
│   │   ├── parents.jsonl
│   │   └── formula_index.json
│   └── eval/
│       └── qa_set.jsonl
│
├── src/microwave_rag/
│   ├── preprocessing/{md_cleaner.py, structure_parser.py, formula_normalizer.py}
│   ├── chunking/{splitter.py, enricher.py, formula_indexer.py}
│   ├── indexing/{embedder_client.py, qdrant_store.py, bm25_index.py, lightrag_builder.py}
│   ├── retrieval/{dense.py, sparse.py, graph.py, hybrid.py, reranker_client.py}
│   ├── generation/{ollama_client.py, context_builder.py, citation.py}
│   ├── pipeline/{ingest.py, query.py}
│   ├── evaluation/{retrieval_metrics.py, ragas_runner.py, human_eval.py}
│   └── utils/{config.py, logger.py, tokenizer.py}
│
├── services/
│   ├── embedding_server/
│   └── reranker_server/
│
├── scripts/
│   ├── 01_clean.py
│   ├── 02_chunk.py
│   ├── 03_build_vector.py
│   ├── 04_build_lightrag.py
│   ├── 05_build_formula_index.py
│   ├── 06_eval.py
│   └── chat_cli.py
│
├── app/
│   ├── api.py
│   └── ui_streamlit.py
│
├── tests/
│   ├── test_chunking_atoms.py
│   ├── test_retrieval.py
│   └── fixtures/
│
└── docs/
    ├── specs/
    │   └── 2026-05-05-microwave-rag-design.md   ← 本文档
    ├── architecture.md
    ├── chunking_strategy.md
    └── eval_report.md
```

---

## 11. 实施计划

### 11.1 总览（约 8–10 周）

```
Week 1   ████ 阶段0: 基础设施
Week 2-3 ████ 阶段1: 数据预处理
Week 3-5 ████ 阶段2: 切块（核心）
Week 5-6 ████ 阶段3: 索引
Week 6-7 ████ 阶段4: 检索+生成
Week 7-8 ████ 阶段5: 评估
Week 8-9 ████ 阶段6: 消融与全书扩展
Week 9-10 ███ 阶段7: 前端 + 答辩
```

### 11.2 阶段细则

| 阶段 | 周 | 目标 | 关键产出 | 验收 |
|---|---|---|---|---|
| 0 基础设施 | 1 | docker-compose 起 qdrant + ollama + embedding + reranker；项目骨架 | 各服务健康检查；CLI hello 通 | 端到端「写死字符串问答」跑通 |
| 1 数据预处理 | 1–2 | 选 2–3 章（Demo），清洗 + 章节树 | interim/clean.md, structure_tree.json | 抽检 30 处公式错误率 < 3% |
| 2 切块（核心） | 2 | 公式感知切分器 + parent/child + contextual + 公式反向索引 | chunks.jsonl 等 | 20 条手标不可切样本全过 |
| 3 索引 | 1 | Qdrant 双向量 + BM25 + LightRAG 图谱（Demo 范围） | 三类索引就绪 | 任意 query 三路均有结果 |
| 4 检索+生成 | 1 | hybrid + RRF + reranker + 上下文拼装 + Ollama 调用 | /query API | 5 道样题人工通过 |
| 5 评估 | 1–2 | Demo 评估集（40 题）+ RAGAs + 人工评分 | eval_report v1 | 达到 Demo 验收门槛 |
| 6 消融 + 全书 | 1–2 | 消融实验 + 全书索引扩展 | 完整实验表 | 全书验收门槛 + 实验数据齐全 |
| 7 前端 + 答辩 | 1 | Streamlit Demo + 答辩 ppt | demo + 报告 | 演示流畅 |

### 11.3 Demo → 全书 切换关键点

- Demo 阶段不要纠结切块策略最优，先打通流水线
- LLM 始终使用 DeepSeek-R1-14B Q4_K_M，Demo 与全书阶段保持一致；扩到全书时只增加索引规模与评估集，模型与 prompt 不变
- 全书阶段重新跑一次 LightRAG 抽取（夜间批跑，预留 8 小时）
- 评估集需重新扩充

---

## 12. 风险与缓解

| 风险 | 概率 | 影响 | 缓解 |
|---|---|---|---|
| mathpix OCR 噪声超预期 | 高 | 高（污染整条流水线） | 上线前 2–3 天专门做清洗 + 规则迭代；维护人工修复清单 |
| 公式感知切块逻辑漏 case | 中 | 高 | 必须有「不可切样本」回归测试；提交前手抽 100 个 chunk 看 |
| 16GB 显存吃紧（14B+三服务） | 中 | 中 | LLM + embedding 驻 GPU（≈13.5GB），reranker 走 CPU 兜底；Ollama `keep_alive` 控制 LLM 驻留 |
| LightRAG 抽取耗时长 | 高 | 低 | 离线夜间批跑；Demo 阶段先在 2–3 章上验证抽取 prompt 质量，再扩全书 |
| R1 输出 `<think>` 块污染下游解析 | 高 | 中 | `OllamaClient` 统一剥离 `<think>...</think>`；utility prompt 显式要求"直接输出"；评估时若 think 段有助于推导题正确率，可在 generation 路径保留 |
| 推理模型在 utility 任务上慢 | 中 | 低 | 离线 utility 任务（contextual 摘要、抽取）批跑接受 2–5× 延迟；若不可接受，未来可叠加 `qwen2.5:7b-instruct` 作为 utility-only 后备模型 |
| LightRAG 图谱质量差（默认 prompt） | 高 | 中 | 中文理工定制 prompt；首次抽完抽样 50 条人工评质量 |
| 生成阶段公式被改写 | 中 | 高（公式准确性是核心评估维度） | Prompt 强约束 + 公式准确性独立打分 + 后处理校验 |
| 评估集偏向定义题，难评推导能力 | 中 | 中 | 强制 L4/L5 由人工出题，占总数 ≥ 25% |

---

## 13. 未来扩展

- 多教材联合（《微波电子学》+《电磁场理论》+《射频电路设计》）
- 多模态（教材中的电路图、史密斯圆图通过 VLM 理解）
- Web 部署（Next.js + 多用户 + RBAC）
- 个性化（学生标注自己的疑难点，加权检索）
- 自动作业批改（学生答案 vs golden answer 的 RAG 评估）

---

## 附录 A — 术语对照

| 缩写 | 全称 | 说明 |
|---|---|---|
| RAG | Retrieval-Augmented Generation | 检索增强生成 |
| RRF | Reciprocal Rank Fusion | 倒数排名融合 |
| BGE | BAAI General Embedding | 智源通用嵌入 |
| MRR | Mean Reciprocal Rank | 平均倒数排名 |
| nDCG | normalized Discounted Cumulative Gain | 归一化折损累计增益 |
| GQA | Grouped Query Attention | 分组查询注意力 |

## 附录 B — 关键参考

- LightRAG: https://github.com/HKUDS/LightRAG
- Qdrant Hybrid Search: https://qdrant.tech/documentation/concepts/hybrid-queries/
- BGE-M3 paper: arXiv:2402.03216
- Anthropic Contextual Retrieval: https://www.anthropic.com/news/contextual-retrieval
- RAGAs: https://docs.ragas.io/

---

## 评审记录

| 日期 | 评审人 | 状态 | 备注 |
|---|---|---|---|
| 2026-05-05 | — | Draft v1.0 | 初版 |
| 2026-05-05 | 用户 | Draft v1.1 | 统一所有大模型角色为 DeepSeek-V4-13B；调整显存编排与消融维度（后修正） |
| 2026-05-06 | 用户 | Draft v1.2 | 修正：DeepSeek-V4 是 MoE 大模型，5060 Ti 16GB 跑不动；切换为 `deepseek-r1:14b`（R1 蒸馏 Qwen-14B 稠密版），tokenizer 改用 Qwen2.5；新增 R1 thinking-token 处理风险 |
