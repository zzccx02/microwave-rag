"""LLM judge: re-classify off-ontology entities into the 7 standard types.

Reads the graphml, finds all entities with non-standard types (UNKNOWN /
other / 其他 / 方程 / 条件), asks qwen3:14b to assign each to one of:
  物理量 / 电路元件 / 公式编号 / 数学符号 / 物理现象 / 方法 / 单位 / SKIP

Output: type_patches.json that postprocess_graph.py applies.

Usage:
    python scripts/llm_judge_types.py \\
        --working-dir data/processed/lightrag_storage_full \\
        --out data/processed/type_patches.json \\
        [--concurrency 8]
"""
from __future__ import annotations
import argparse
import asyncio
import io
import json
import re
import sys
from pathlib import Path

import networkx as nx

from microwave_rag.utils import load_config
from microwave_rag.generation import OllamaClient

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")


STANDARD_TYPES = {"物理量", "电路元件", "公式编号", "数学符号",
                  "物理现象", "方法", "单位"}
VALID_TYPES = STANDARD_TYPES | {"SKIP"}

# Anything not in STANDARD_TYPES is off-ontology and gets re-judged.
# Includes legacy (UNKNOWN/other/其他/方程/条件) + V2-invented
# (参考文献/矩阵/图表/期刊/人名/表格 etc.).


SYSTEM_PROMPT = """你是一个微波物理领域的实体类型分类专家。

你的唯一任务：把给定实体准确分类到下面 8 个标签之一，输出 JSON。

标签集（必须严格使用这些字符串，不要发明新的）：
- 物理量：可测量的物理性质（电压/阻抗/相位常数/电流密度/等离子体频率降低因子等）
- 电路元件：实体器件（行波管/速调管/漂移管/波导/电子注/纵向磁场等）
- 公式编号：(X.Y.Z) 形式的公式编号
- 数学符号：符号表达（β/ω/k/E_z/∇²/∂/∂t 等）
- 物理现象：现象/过程/状态（速度调制/群聚/空间电荷波/单速注/谐振等）
- 方法：理论/技术/分析方法（小信号假定/扰动法/电子注流体模型/罗威林分析等）
- 单位：物理单位（欧姆/法拉/赫兹等）
- SKIP：人名 / 期刊缩写（JAP/BSTJ）/ 图表号（图3.7/表3.2）/ 参考文献号（〔35〕）
        / 泛词（"方程"/"公式"/"系数" 这种meta词）/ 无意义片段

输出格式（严格 JSON，不要任何前后文）：
{"new_type": "物理量", "reason": "10字以内简要理由"}
"""


JSON_RE = re.compile(r'\{[^{}]*"new_type"[^{}]*\}', re.DOTALL)


def parse_response(text: str) -> dict | None:
    """Extract JSON from LLM response. Tolerates extra text around it."""
    text = text.strip()
    # Try direct parse first
    try:
        d = json.loads(text)
        if isinstance(d, dict) and "new_type" in d:
            return d
    except json.JSONDecodeError:
        pass
    # Fallback: regex
    m = JSON_RE.search(text)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return None


async def judge_one(
    llm: OllamaClient,
    sem: asyncio.Semaphore,
    name: str,
    cur_type: str,
    desc: str,
) -> tuple[str, dict | None]:
    """Ask LLM to classify this entity. Returns (name, patch_or_none)."""
    user_prompt = (
        f"实体名: {name}\n"
        f"当前错误类型: {cur_type}\n"
        f"描述: {desc[:200]}\n\n"
        "请输出 JSON。"
    )
    async with sem:
        # OllamaClient.generate is sync; run in default executor for concurrency.
        loop = asyncio.get_event_loop()
        try:
            resp = await loop.run_in_executor(
                None,
                lambda: llm.generate(
                    system=SYSTEM_PROMPT,
                    user=user_prompt,
                    max_tokens=128,
                    temperature=0.0,
                    enable_thinking=False,
                ),
            )
        except Exception as e:
            print(f"  [error] {name}: {e}")
            return name, None
    parsed = parse_response(resp)
    if not parsed:
        print(f"  [bad json] {name}: {resp[:80]}")
        return name, None
    nt = parsed.get("new_type", "").strip()
    if nt not in VALID_TYPES:
        print(f"  [invalid type] {name} → '{nt}', falling back to SKIP")
        return name, {"new_type": "SKIP", "reason": f"LLM said {nt}"}
    return name, parsed


async def run(args) -> None:
    cfg = load_config(args.config)
    llm = OllamaClient(host=cfg.llm.host, model_tag=args.model, timeout=120)

    graphml = Path(args.working_dir) / "graph_chunk_entity_relation.graphml"
    G = nx.read_graphml(str(graphml))

    targets = [
        (n, d.get("entity_type", "?"),
         (d.get("description", "") or "").split("<SEP>")[0])
        for n, d in G.nodes(data=True)
        if d.get("entity_type") not in STANDARD_TYPES
    ]
    print(f"=== LLM JUDGE TYPES ===")
    print(f"  graphml: {graphml}")
    print(f"  off-ontology entities: {len(targets)}")
    print(f"  model: {args.model}, concurrency: {args.concurrency}")

    sem = asyncio.Semaphore(args.concurrency)
    tasks = [judge_one(llm, sem, n, t, d) for n, t, d in targets]
    results = []
    for i, coro in enumerate(asyncio.as_completed(tasks), 1):
        name, patch = await coro
        if patch:
            results.append((name, patch))
        if i % 10 == 0:
            print(f"  progress: {i}/{len(targets)}")

    patches = {name: patch for name, patch in results}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(patches, ensure_ascii=False, indent=2),
                   encoding="utf-8")

    # Summary
    from collections import Counter
    new_types = Counter(p["new_type"] for p in patches.values())
    print(f"\n[done] wrote {len(patches)} patches to {out}")
    print(f"  new type distribution:")
    for t, c in new_types.most_common():
        print(f"    {t}: {c}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--working-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model", default="qwen3:14b")
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
