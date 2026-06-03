"""Post-process a LightRAG knowledge graph to fix common quality issues.

Operations (in order, all on by default):
  1. Formula normalization — merge "(3.2.15)" / "3.2.15" / "公式(3.2.15)" /
     "式(3.2.15)" into canonical "(X.Y.Z)" form
  2. Meta-entity blacklist — delete standalone "方程" / "公式" / "数学符号" etc.
  3. Type patches — apply LLM judge re-classification (UNKNOWN/other → 7 types)
  4. Merge patches — apply LLM judge dedup proposals

Usage:
    python scripts/postprocess_graph.py \\
        --working-dir data/processed/lightrag_storage_full \\
        --out-dir data/processed/lightrag_storage_full_clean \\
        [--type-patches data/processed/type_patches.json] \\
        [--merge-patches data/processed/merge_patches.json]

The script ONLY patches the graphml file. The vdb_*.json and kv_store_*.json
files in the LightRAG working dir are NOT updated — for visualization and
analysis the graphml alone is sufficient. For full retrieval through
LightRAG you'd need to extend this to keep all stores consistent.
"""
from __future__ import annotations
import argparse
import io
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx

# Force UTF-8 stdout so Chinese entity names and unicode glyphs render in
# Windows GBK consoles instead of crashing or mojibaking.
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")


FORMULA_NUM_RE = re.compile(r"(\d+\.\d+\.\d+)")

# Meta-words that pollute the graph as standalone entities (high-degree noise).
# We only delete EXACT matches — modifier-prefixed concepts like "波动方程" or
# "电流密度" stay (they're real entities).
META_BLACKLIST: set[str] = {
    "方程", "公式", "公式编号",
    "物理量", "物理现象", "数学符号", "电路元件", "方法", "单位",
    "电磁场量", "电流分量", "直流部分",
    "系数", "符号", "条件",
}

# Formula-bearing entity types we treat as eligible for normalization.
FORMULA_TYPES = {"公式编号", "UNKNOWN", "方程", "other", "其他"}


def canonical_formula(name: str) -> str | None:
    m = FORMULA_NUM_RE.search(name)
    return f"({m.group(1)})" if m else None


def is_formula_entity(name: str, entity_type: str) -> bool:
    return FORMULA_NUM_RE.search(name) is not None and entity_type in FORMULA_TYPES


# ============================================================
# Edge / node merging
# ============================================================

def _concat_sep(existing: str, incoming: str) -> str:
    if not incoming:
        return existing
    if not existing:
        return incoming
    parts = set(existing.split("<SEP>"))
    if incoming in parts:
        return existing
    return f"{existing}<SEP>{incoming}"


def merge_node_attrs(G: nx.Graph, keep: str, drop: str) -> None:
    keep_data, drop_data = G.nodes[keep], G.nodes[drop]
    for k in ("description", "source_id"):
        keep_data[k] = _concat_sep(keep_data.get(k, ""), drop_data.get(k, ""))


def merge_edge_attrs(G: nx.Graph, u: str, v: str, src_data: dict) -> None:
    if G.has_edge(u, v):
        ed = G.edges[u, v]
        try:
            w = float(ed.get("weight", 1.0)) + float(src_data.get("weight", 1.0))
            ed["weight"] = str(w)
        except (ValueError, TypeError):
            pass
        for k in ("description", "source_id"):
            ed[k] = _concat_sep(ed.get(k, ""), src_data.get(k, ""))
        a_kw = {x for x in (ed.get("keywords") or "").split(",") if x}
        b_kw = {x for x in (src_data.get("keywords") or "").split(",") if x}
        ed["keywords"] = ",".join(sorted(a_kw | b_kw))
    else:
        G.add_edge(u, v, **src_data)


def merge_two_nodes(G: nx.Graph, keep: str, drop: str) -> None:
    if keep == drop or keep not in G or drop not in G:
        return
    merge_node_attrs(G, keep, drop)
    for nb in list(G.neighbors(drop)):
        if nb == keep:
            continue
        edge_data = dict(G.edges[drop, nb])
        merge_edge_attrs(G, keep, nb, edge_data)
    G.remove_node(drop)


# ============================================================
# Layer 3 — formula normalization
# ============================================================

def normalize_formulas(G: nx.Graph) -> dict:
    """Merge all formula naming variants to canonical (X.Y.Z)."""
    groups: dict[str, list[str]] = defaultdict(list)
    for n, d in G.nodes(data=True):
        canon = canonical_formula(n)
        if canon and is_formula_entity(n, d.get("entity_type", "?")):
            groups[canon].append(n)

    merged_count = renamed_count = 0
    for canon, variants in groups.items():
        if not variants:
            continue
        # Determine keep node: prefer canon itself if exists, else rename first
        if canon in G:
            keep = canon
        else:
            first = variants[0]
            if first != canon:
                nx.relabel_nodes(G, {first: canon}, copy=False)
                renamed_count += 1
                # If renaming clobbered another node also named canon, networkx
                # silently fails — handle by re-checking variants list
            keep = canon
        # Merge remaining variants
        for v in variants:
            if v != keep and v in G:
                merge_two_nodes(G, keep, v)
                merged_count += 1
        if canon in G:
            G.nodes[canon]["entity_type"] = "公式编号"

    return {"groups": len(groups), "merged_nodes": merged_count, "renamed": renamed_count}


# ============================================================
# Layer 2 Pass B — meta-entity blacklist
# ============================================================

def remove_meta_entities(G: nx.Graph) -> dict:
    to_delete = [n for n in G.nodes if n in META_BLACKLIST]
    for n in to_delete:
        G.remove_node(n)
    return {"deleted": len(to_delete), "names": to_delete}


# ============================================================
# Layer 2 Pass A — apply type reclassification patches
# ============================================================

def apply_type_patches(G: nx.Graph, patches: dict) -> dict:
    applied = skipped = missing = 0
    for name, patch in patches.items():
        if name not in G:
            missing += 1
            continue
        new_type = patch.get("new_type") if isinstance(patch, dict) else patch
        if new_type == "SKIP":
            G.remove_node(name)
            skipped += 1
        elif new_type:
            G.nodes[name]["entity_type"] = new_type
            applied += 1
    return {"applied": applied, "skipped": skipped, "missing": missing}


# ============================================================
# Layer 2 Pass C — apply merge patches
# ============================================================

def apply_merge_patches(G: nx.Graph, patches: dict) -> dict:
    merged = missing = 0
    for group in patches.get("merge_groups", []):
        if len(group) < 2:
            continue
        keep = group[0]
        if keep not in G:
            missing += 1
            continue
        for drop in group[1:]:
            if drop in G and drop != keep:
                merge_two_nodes(G, keep, drop)
                merged += 1
            else:
                missing += 1
    return {"merged": merged, "missing": missing}


# ============================================================
# Tier 0.4 — prune isolated math symbols
# ============================================================

def prune_isolated_symbols(G: nx.Graph) -> dict:
    """Delete deg=0 nodes whose entity_type is 数学符号.

    Most of these are single-use formula symbols (J_{1z}, E_{0r}, ∂²E/∂t²)
    that LLM extracted from formulas but never linked to anything. They
    inflate node count without contributing structure.
    """
    targets = [
        n for n, d in G.nodes(data=True)
        if G.degree(n) == 0 and d.get("entity_type") == "数学符号"
    ]
    for n in targets:
        G.remove_node(n)
    return {"deleted": len(targets), "sample": targets[:8]}


# ============================================================
# Tier 0.3 — apply relation enrichment patches
# ============================================================

def apply_enrichment_patches(G: nx.Graph, patches: dict) -> dict:
    """Add edges proposed by llm_judge_enrich.py.

    Input format: {"enrichments": [{"source": str, "target": str,
                                    "relation_type": str, "reason": str}, ...]}
    """
    added = skipped_missing = skipped_existing = 0
    for item in patches.get("enrichments", []):
        s, t = item.get("source"), item.get("target")
        if not s or not t or s == t:
            skipped_missing += 1
            continue
        if s not in G or t not in G:
            skipped_missing += 1
            continue
        if G.has_edge(s, t):
            skipped_existing += 1
            continue
        rel = item.get("relation_type", "enriched")
        reason = item.get("reason", "")
        G.add_edge(s, t,
                   weight="1.0",
                   keywords=rel,
                   description=reason,
                   source_id="llm_enrichment",
                   file_path="enrichment",
                   created_at="0",
                   truncate="")
        added += 1
    return {"added": added, "skipped_missing": skipped_missing,
            "skipped_existing": skipped_existing}


# ============================================================
# Stats
# ============================================================

def compute_stats(G: nx.Graph) -> dict:
    n = G.number_of_nodes()
    if n == 0:
        return {"nodes": 0, "edges": 0, "components": 0, "largest_component_pct": 0,
                "isolated": 0, "isolated_pct": 0, "avg_degree": 0, "type_distribution": {}}
    types = Counter(d.get("entity_type", "?") for _, d in G.nodes(data=True))
    iso = sum(1 for x in G.nodes if G.degree(x) == 0)
    comps = list(nx.connected_components(G.to_undirected()))
    largest_pct = max(len(c) for c in comps) / n * 100
    avg_deg = 2 * G.number_of_edges() / n
    return {
        "nodes": n,
        "edges": G.number_of_edges(),
        "components": len(comps),
        "largest_component_pct": round(largest_pct, 1),
        "isolated": iso,
        "isolated_pct": round(iso / n * 100, 1),
        "avg_degree": round(avg_deg, 2),
        "type_distribution": dict(types),
    }


def print_diff(before: dict, after: dict) -> None:
    print("\n=== STATS BEFORE → AFTER ===")
    fmt = lambda b, a, key: f"{b[key]} → {a[key]}  ({a[key]-b[key]:+})"
    print(f"  nodes:           {fmt(before, after, 'nodes')}")
    print(f"  edges:           {fmt(before, after, 'edges')}")
    print(f"  components:      {before['components']} → {after['components']}")
    print(f"  largest comp:    {before['largest_component_pct']}% → {after['largest_component_pct']}%")
    print(f"  isolated:        {before['isolated']} ({before['isolated_pct']}%) → {after['isolated']} ({after['isolated_pct']}%)")
    print(f"  avg degree:      {before['avg_degree']} → {after['avg_degree']}")
    print(f"\n  type distribution before:")
    for t, c in sorted(before["type_distribution"].items(), key=lambda x: -x[1]):
        print(f"    {t}: {c}")
    print(f"  type distribution after:")
    for t, c in sorted(after["type_distribution"].items(), key=lambda x: -x[1]):
        print(f"    {t}: {c}")


# ============================================================
# Main
# ============================================================

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--working-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--type-patches", default=None,
                    help="JSON output from llm_judge_types.py")
    ap.add_argument("--merge-patches", default=None,
                    help="JSON output from llm_judge_dedup.py")
    ap.add_argument("--enrichment-patches", default=None,
                    help="JSON output from llm_judge_enrich.py")
    ap.add_argument("--prune-isolated-symbols", action="store_true",
                    help="delete deg=0 数学符号 nodes (recommended after dedup)")
    ap.add_argument("--skip-formula-normalize", action="store_true")
    ap.add_argument("--skip-meta-blacklist", action="store_true")
    args = ap.parse_args()

    src = Path(args.working_dir) / "graph_chunk_entity_relation.graphml"
    if not src.exists():
        raise SystemExit(f"graphml not found: {src}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "graph_chunk_entity_relation.graphml"

    G = nx.read_graphml(str(src))
    before = compute_stats(G)

    print(f"=== POSTPROCESS ===")
    print(f"  input:  {src}")
    print(f"  output: {out}")

    if not args.skip_formula_normalize:
        s = normalize_formulas(G)
        print(f"\n[1] normalize_formulas: {s['groups']} canonical formulas, "
              f"merged {s['merged_nodes']} variant nodes, renamed {s['renamed']}")

    if not args.skip_meta_blacklist:
        s = remove_meta_entities(G)
        print(f"[2] remove_meta_entities: deleted {s['deleted']} → {s['names']}")

    if args.type_patches:
        with open(args.type_patches, encoding="utf-8") as f:
            patches = json.load(f)
        s = apply_type_patches(G, patches)
        print(f"[3] apply_type_patches: reclassified={s['applied']}, "
              f"skipped={s['skipped']}, missing={s['missing']}")

    if args.merge_patches:
        with open(args.merge_patches, encoding="utf-8") as f:
            patches = json.load(f)
        s = apply_merge_patches(G, patches)
        print(f"[4] apply_merge_patches: merged={s['merged']}, missing={s['missing']}")

    if args.enrichment_patches:
        with open(args.enrichment_patches, encoding="utf-8") as f:
            patches = json.load(f)
        s = apply_enrichment_patches(G, patches)
        print(f"[5] apply_enrichment_patches: added={s['added']}, "
              f"missing={s['skipped_missing']}, existing={s['skipped_existing']}")

    if args.prune_isolated_symbols:
        s = prune_isolated_symbols(G)
        print(f"[6] prune_isolated_symbols: deleted {s['deleted']} → sample {s['sample']}")

    nx.write_graphml(G, str(out))
    after = compute_stats(G)
    print_diff(before, after)
    print(f"\n[done] wrote {out}")


if __name__ == "__main__":
    main()
