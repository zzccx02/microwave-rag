"""LLM judge: propose entity merges for dedup.

Auto-discovers candidate clusters (entities sharing a substring like "电子注")
and asks qwen3:14b to decide which should be merged vs kept separate.

Merging rules baked into the prompt:
  - Merge: 同义词/异称（电子注 ≡ 电子束）, 表述变体（空间电荷波 ≡ 空间电荷波传播）
  - Keep separate: 真正的不同概念，父子关系（电子注 vs 圆柱形电子注）

Output: merge_proposals.json that postprocess_graph.py applies.

Usage:
    python scripts/llm_judge_dedup.py \\
        --working-dir data/processed/lightrag_storage_full \\
        --out data/processed/merge_patches.json \\
        [--min-cluster-size 3] [--max-cluster-size 15] [--concurrency 4]
"""
from __future__ import annotations
import argparse
import asyncio
import io
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import networkx as nx

from microwave_rag.utils import load_config
from microwave_rag.generation import OllamaClient

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")


SYSTEM_PROMPT_STANDARD = """你是微波物理领域的实体去重专家。

任务：判断给定的一组实体中哪些应该合并为同一实体，哪些是不同概念应该保留。

合并规则：
1. 同义词/异称必须合并：电子注 ≡ 电子束 ≡ 电子流
2. 表述变体合并：空间电荷波 ≡ 空间电荷波传播 ≡ 空间电荷波模式
3. 父子/特化关系保留：电子注 ≠ 圆柱形电子注（后者是子类）
4. 修饰差异显著则保留：空间电荷波 ≠ 快空间电荷波 ≠ 慢空间电荷波
5. 物理量与符号保留：相位常数 ≠ β（一个是物理量，一个是数学符号）
6. 公式编号永不合并（已在 normalize 阶段处理）

输出严格 JSON 格式（无任何前后文）：
{
  "merge_groups": [
    ["规范名", "异名1", "异名2"],
    ["另一组规范名", "异名"]
  ],
  "keep_separate": ["实体A", "实体B"]
}

注意：merge_groups 每组的第一个名字是要保留的"规范名"。
如果没有任何应该合并的实体，输出 {"merge_groups": [], "keep_separate": [所有实体名]}。
"""


SYSTEM_PROMPT_AGGRESSIVE = """你是微波物理领域的实体去重专家。**激进合并模式**。

默认应该合并，除非有明确的物理学理由保持分离。

合并规则（按优先级）：
1. 同义词/异称必须合并：电子注 ≡ 电子束 ≡ 电子流 ≡ 电子流体
2. 表述变体必须合并：空间电荷波 ≡ 空间电荷波传播 ≡ 空间电荷波模式 ≡ 空间电荷波现象
3. **修饰语+基础概念应该合并**（关键差异！）：动电压 ≡ 电压 ≡ 高频电压（修饰语只是上下文，本质是同一物理量）
4. **同类细分应该合并到父概念**（关键差异！）：动态电子注 / 周期静电聚焦电子注 / 圆柱形电子注 / 有限磁场聚焦电子注 都合并到「电子注」（修饰语是场景，不是新实体）
5. 边缘实体（在原始章节出现 < 3 次的低 deg 概念）优先合并到最近的高 deg 父概念
6. 公式/方程对应物合并到同概念：电子运动方程 ≡ 电子流体运动方程 ≡ 电磁流体运动方程

**仅以下情况保持分离**（少数派！）：
- 物理学上确实是不同范畴的概念（电场 ≠ 磁场，相速 ≠ 群速，物理量 ≠ 对应的数学符号）
- 在本章中分别有独立的章节小标题专门讨论（如§3.5 的快/慢/表面空间电荷波，是 3 种 by-design 的不同模式）
- 数值差异在物理上 critical（截止频率 ≠ 等离子体频率）

注意：宁可错合也不要错分。后续可通过手工 review 拆开误合并的；但漏合并的就永远是图谱里的噪声。

输出严格 JSON 格式（无任何前后文）：
{
  "merge_groups": [
    ["规范名(最常见/最短/最权威)", "异名1", "异名2"],
    ["另一组规范名", "异名"]
  ],
  "keep_separate": ["确实独立的实体"]
}
"""


# Default to standard prompt; --aggressive flag switches to aggressive.
SYSTEM_PROMPT = SYSTEM_PROMPT_STANDARD


def auto_discover_clusters(
    G: nx.Graph,
    min_size: int = 3,
    max_size: int = 15,
    min_substr_len: int = 2,
    max_substr_len: int = 4,
) -> list[tuple[str, list[str]]]:
    """Group entities by shared character substring. Returns (substring, members)."""
    substr_to_names: dict[str, set[str]] = defaultdict(set)
    names = list(G.nodes)
    for n in names:
        # Skip pure formula nodes — handled by normalize_formulas
        if re.search(r"\d+\.\d+\.\d+", n):
            continue
        # Skip pure math symbol nodes (single char or has no Chinese)
        if len(n) <= 1:
            continue
        for L in range(min_substr_len, max_substr_len + 1):
            for i in range(len(n) - L + 1):
                substr = n[i:i + L]
                # Only Chinese substrings (no spaces, ascii, digits, punctuation)
                if not all('一' <= c <= '鿿' for c in substr):
                    continue
                substr_to_names[substr].add(n)

    # Keep only substrings that group enough names
    clusters = []
    seen_signatures = set()
    for substr, members in sorted(
        substr_to_names.items(), key=lambda x: (-len(x[1]), -len(x[0]))
    ):
        if not (min_size <= len(members) <= max_size):
            continue
        # Avoid duplicate clusters via member-set signature
        sig = frozenset(members)
        if sig in seen_signatures:
            continue
        seen_signatures.add(sig)
        clusters.append((substr, sorted(members, key=lambda x: -G.degree(x))))
    return clusters


def parse_response(text: str) -> dict | None:
    """Extract JSON from LLM response."""
    text = text.strip()
    # Strip markdown code fences if present
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        d = json.loads(text)
        if isinstance(d, dict) and "merge_groups" in d:
            return d
    except json.JSONDecodeError:
        pass
    # Fallback: find first balanced {...}
    depth = 0
    start = -1
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                try:
                    d = json.loads(text[start:i + 1])
                    if isinstance(d, dict) and "merge_groups" in d:
                        return d
                except json.JSONDecodeError:
                    pass
    return None


async def judge_cluster(
    llm: OllamaClient,
    sem: asyncio.Semaphore,
    G: nx.Graph,
    substr: str,
    members: list[str],
) -> tuple[str, dict | None]:
    """Send one cluster to LLM, return parsed merge_groups."""
    listing = "\n".join(
        f"  {i+1}. {n}  [类型={G.nodes[n].get('entity_type','?')}, deg={G.degree(n)}]"
        for i, n in enumerate(members)
    )
    user_prompt = (
        f"以下 {len(members)} 个实体都包含 \"{substr}\"，可能存在重复：\n\n"
        f"{listing}\n\n"
        "请输出 JSON。"
    )
    async with sem:
        loop = asyncio.get_event_loop()
        try:
            resp = await loop.run_in_executor(
                None,
                lambda: llm.generate(
                    system=SYSTEM_PROMPT,
                    user=user_prompt,
                    max_tokens=512,
                    temperature=0.0,
                    enable_thinking=False,
                ),
            )
        except Exception as e:
            print(f"  [error] cluster '{substr}': {e}")
            return substr, None
    parsed = parse_response(resp)
    if not parsed:
        print(f"  [bad json] cluster '{substr}': {resp[:120]}")
        return substr, None
    # Sanity-check: all names in merge_groups should be from `members`
    member_set = set(members)
    valid_groups = []
    for grp in parsed.get("merge_groups", []):
        if not isinstance(grp, list) or len(grp) < 2:
            continue
        in_set = [x for x in grp if x in member_set]
        if len(in_set) >= 2:
            valid_groups.append(in_set)
    parsed["merge_groups"] = valid_groups
    return substr, parsed


async def run(args) -> None:
    cfg = load_config(args.config)
    llm = OllamaClient(host=cfg.llm.host, model_tag=args.model, timeout=120)

    graphml = Path(args.working_dir) / "graph_chunk_entity_relation.graphml"
    G = nx.read_graphml(str(graphml))

    clusters = auto_discover_clusters(
        G, min_size=args.min_cluster_size, max_size=args.max_cluster_size
    )
    print(f"=== LLM JUDGE DEDUP ===")
    print(f"  graphml: {graphml}")
    print(f"  discovered {len(clusters)} candidate clusters "
          f"(size {args.min_cluster_size}-{args.max_cluster_size})")
    print(f"  model: {args.model}, concurrency: {args.concurrency}")

    sem = asyncio.Semaphore(args.concurrency)
    tasks = [judge_cluster(llm, sem, G, s, m) for s, m in clusters]

    all_merge_groups = []
    seen_node_signatures = set()
    completed = 0
    for coro in asyncio.as_completed(tasks):
        substr, result = await coro
        completed += 1
        if completed % 10 == 0:
            print(f"  progress: {completed}/{len(clusters)}")
        if not result:
            continue
        for grp in result["merge_groups"]:
            sig = frozenset(grp)
            if sig in seen_node_signatures:
                continue
            seen_node_signatures.add(sig)
            all_merge_groups.append(grp)

    # Resolve conflicts: a node may appear in multiple merge groups.
    # Strategy: union-find style. If A∈grp1 with B and A∈grp2 with C, merge to {A,B,C}.
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for grp in all_merge_groups:
        for x in grp:
            parent.setdefault(x, x)
        for x in grp[1:]:
            union(grp[0], x)

    # Reconstruct merged groups (preserving keep-name preference: prefer the
    # node with highest degree, falling back to shortest name as tiebreak).
    components: dict[str, list[str]] = defaultdict(list)
    for node in parent:
        components[find(node)].append(node)

    final_groups = []
    for root, members in components.items():
        if len(members) < 2:
            continue
        # Reorder so canonical (= keep node) is first: highest degree, then shortest name
        members.sort(key=lambda x: (-G.degree(x) if x in G else 0, len(x)))
        final_groups.append(members)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"merge_groups": final_groups}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n[done] {len(final_groups)} merge groups → {out}")
    if final_groups:
        print("  sample:")
        for g in final_groups[:8]:
            print(f"    {g[0]} ← {g[1:]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--working-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model", default="qwen3:14b")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--min-cluster-size", type=int, default=3)
    ap.add_argument("--max-cluster-size", type=int, default=15)
    ap.add_argument("--aggressive", action="store_true",
                    help="use aggressive merge prompt (default to merge unless clear reason not to)")
    args = ap.parse_args()
    if args.aggressive:
        global SYSTEM_PROMPT
        SYSTEM_PROMPT = SYSTEM_PROMPT_AGGRESSIVE
        print("[mode] AGGRESSIVE — defaults to merge")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
