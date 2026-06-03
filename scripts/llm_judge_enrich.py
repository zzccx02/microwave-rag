"""LLM judge: enrich isolated nodes with relations to main-component hubs.

For each isolated node (deg=0), asks qwen3:14b to identify which top-K hubs
in the main component this entity should connect to, and what relation type.

Output: enrichment_patches.json that postprocess_graph.py applies via --enrichment-patches.

Strategy:
  - Find isolated nodes (often peripheral concepts that lost edges due to dedup)
  - Find top-K hubs (most central concepts)
  - For each isolated node: ask LLM "which hubs is this related to, max 3"
  - LLM is told to output empty list if no real relation exists (prevent hallucination)

Usage:
    python scripts/llm_judge_enrich.py \\
        --working-dir data/processed/lightrag_storage_full_v2_clean \\
        --out data/processed/enrichment_patches.json \\
        [--top-k-hubs 25] [--max-relations-per-node 3] [--concurrency 4]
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


SYSTEM_PROMPT = """你是微波物理领域的实体关系发现专家。

任务：给定一个孤立实体和图谱中的核心概念列表，判断该实体应该与哪些核心概念建立有物理意义的关系。

输出严格 JSON 格式（无任何前后文）：
{
  "relations": [
    {"target": "核心概念名（必须 exactly 在候选列表里）", "relation_type": "10字以内类型词", "reason": "20字以内解释"},
    {"target": "...", "relation_type": "...", "reason": "..."}
  ]
}

铁规则：
1. **target 必须 exactly 出现在我给的候选列表中**，名字一字不差（包括括号、空格、符号）
2. **如果实体和任何核心概念都没有清晰的物理关联，输出 {"relations": []}** —— 宁可空也不要硬凑
3. **最多 3 条关系**
4. relation_type 要具体且物理化（如「定义符号」/「数学表示」/「物理量描述」/「应用场景」/「前置条件」/「推导基础」/「类比关系」），**不要用"相关"/"有关"这种空词**
5. reason 必须说明为什么这两者有物理关系，不能是同义复述
"""


def find_isolated_nodes(G: nx.Graph) -> list[tuple[str, str, str]]:
    """Return [(name, type, short_desc), ...] for all degree-0 nodes."""
    out = []
    for n, d in G.nodes(data=True):
        if G.degree(n) == 0:
            etype = d.get("entity_type", "?")
            desc = (d.get("description", "") or "").split("<SEP>")[0][:120]
            out.append((n, etype, desc))
    return out


def find_top_hubs(G: nx.Graph, k: int = 25) -> list[tuple[str, str, str]]:
    """Top K nodes by degree, returned as [(name, type, short_desc)]."""
    main_comp = max(nx.connected_components(G.to_undirected()), key=len)
    main_nodes = [(n, G.degree(n), G.nodes[n]) for n in main_comp]
    main_nodes.sort(key=lambda x: -x[1])
    out = []
    for n, deg, d in main_nodes[:k]:
        etype = d.get("entity_type", "?")
        desc = (d.get("description", "") or "").split("<SEP>")[0][:80]
        out.append((n, etype, desc))
    return out


def parse_response(text: str) -> dict | None:
    """Extract JSON from LLM response."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        d = json.loads(text)
        if isinstance(d, dict) and "relations" in d:
            return d
    except json.JSONDecodeError:
        pass
    # Fallback: balanced braces
    depth, start = 0, -1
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
                    if isinstance(d, dict) and "relations" in d:
                        return d
                except json.JSONDecodeError:
                    pass
    return None


def format_hubs_list(hubs: list[tuple[str, str, str]]) -> str:
    return "\n".join(
        f"{i+1}. {n}  [类型={t}]  — {desc}"
        for i, (n, t, desc) in enumerate(hubs)
    )


async def judge_one(
    llm: OllamaClient,
    sem: asyncio.Semaphore,
    name: str,
    etype: str,
    desc: str,
    hubs_list: str,
    valid_hub_names: set[str],
    max_relations: int,
) -> tuple[str, list[dict]]:
    user_prompt = (
        f"孤立实体：\n"
        f"名称: {name}\n"
        f"类型: {etype}\n"
        f"描述: {desc}\n\n"
        f"候选核心概念（target 必须 exactly 来自此列表）：\n"
        f"{hubs_list}\n\n"
        f"请输出 JSON。最多 {max_relations} 条关系。"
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
            print(f"  [error] {name}: {e}")
            return name, []
    parsed = parse_response(resp)
    if not parsed:
        print(f"  [bad json] {name}: {resp[:80]}")
        return name, []
    valid = []
    for rel in parsed.get("relations", [])[:max_relations]:
        if not isinstance(rel, dict):
            continue
        tgt = rel.get("target", "").strip()
        if tgt not in valid_hub_names:
            # LLM hallucinated a target name. Skip.
            continue
        valid.append({
            "source": name,
            "target": tgt,
            "relation_type": rel.get("relation_type", "enriched"),
            "reason": rel.get("reason", ""),
        })
    return name, valid


async def run(args) -> None:
    cfg = load_config(args.config)
    llm = OllamaClient(host=cfg.llm.host, model_tag=args.model, timeout=120)

    graphml = Path(args.working_dir) / "graph_chunk_entity_relation.graphml"
    G = nx.read_graphml(str(graphml))

    isolated = find_isolated_nodes(G)
    hubs = find_top_hubs(G, k=args.top_k_hubs)
    hubs_list_str = format_hubs_list(hubs)
    valid_hub_names = {h[0] for h in hubs}

    print(f"=== LLM JUDGE ENRICH ===")
    print(f"  graphml: {graphml}")
    print(f"  isolated nodes: {len(isolated)}")
    print(f"  top hubs: {len(hubs)} (deg {G.degree(hubs[0][0])} ... {G.degree(hubs[-1][0])})")
    print(f"  model: {args.model}, concurrency: {args.concurrency}, max_rel: {args.max_relations_per_node}")

    sem = asyncio.Semaphore(args.concurrency)
    tasks = [judge_one(llm, sem, n, t, d, hubs_list_str, valid_hub_names,
                       args.max_relations_per_node) for n, t, d in isolated]

    all_enrichments = []
    nodes_with_relations = 0
    for i, coro in enumerate(asyncio.as_completed(tasks), 1):
        name, rels = await coro
        if rels:
            all_enrichments.extend(rels)
            nodes_with_relations += 1
        if i % 20 == 0:
            print(f"  progress: {i}/{len(isolated)}  ({len(all_enrichments)} edges so far)")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"enrichments": all_enrichments}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n[done] {len(all_enrichments)} new edges proposed "
          f"({nodes_with_relations}/{len(isolated)} isolated nodes got at least 1 edge)")
    print(f"  wrote {out}")

    # Quick distribution preview
    if all_enrichments:
        from collections import Counter
        type_counts = Counter(e["relation_type"][:15] for e in all_enrichments)
        print(f"  top relation_type values:")
        for t, c in type_counts.most_common(10):
            print(f"    {t}: {c}")
        tgt_counts = Counter(e["target"] for e in all_enrichments)
        print(f"  top targets:")
        for t, c in tgt_counts.most_common(10):
            print(f"    {t}: {c}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--working-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model", default="qwen3:14b")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--top-k-hubs", type=int, default=25)
    ap.add_argument("--max-relations-per-node", type=int, default=3)
    args = ap.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
