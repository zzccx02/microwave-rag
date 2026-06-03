"""Visualize a LightRAG knowledge graph as an interactive HTML.

Usage:
    python scripts/visualize_graph.py \\
        --working-dir data/processed/lightrag_storage_smoke \\
        --out graph.html

Open the resulting HTML in any browser. Drag nodes, scroll to zoom, hover for
descriptions. Color encodes entity_type, node size encodes degree (more edges
= more central concept).
"""
from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path

import networkx as nx
from pyvis.network import Network


# Color palette tuned for dark background. One color per ENTITY_TYPES_ZH bucket.
TYPE_COLORS = {
    "物理量":   "#ff6b6b",   # red — physical quantities
    "电路元件": "#4ecdc4",   # teal — circuit elements
    "公式编号": "#ffe66d",   # yellow — formula numbers
    "数学符号": "#a8e6cf",   # mint — math symbols
    "物理现象": "#ffaaa5",   # salmon — phenomena
    "方法":     "#dcedc1",   # pale green — methods
    "单位":     "#c9b1ff",   # lavender — units
}
DEFAULT_COLOR = "#888888"


def shorten(text: str, n: int) -> str:
    text = text.replace("<SEP>", " · ")
    return text if len(text) <= n else text[:n] + "…"


def build_html(graphml_path: Path, out_html: Path) -> None:
    G = nx.read_graphml(str(graphml_path))
    print(f"loaded {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    type_counts = Counter(d.get("entity_type", "?") for _, d in G.nodes(data=True))
    print("entity type distribution:")
    for t, n in type_counts.most_common():
        print(f"  {t}: {n}")

    net = Network(
        height="100vh",
        width="100%",
        bgcolor="#1e1e2e",
        font_color="#e0e0e0",
        directed=False,
        notebook=False,
        cdn_resources="remote",
    )

    # Force-directed physics — Barnes-Hut handles 100-1000 nodes nicely.
    net.barnes_hut(
        gravity=-15000,
        central_gravity=0.2,
        spring_length=120,
        spring_strength=0.04,
        damping=0.85,
    )

    # Add nodes — size scales with degree (centrality), color by type.
    for node_id, data in G.nodes(data=True):
        etype = data.get("entity_type", "?")
        desc = data.get("description", "")
        deg = G.degree(node_id)
        size = 12 + min(deg * 4, 60)
        title = (
            f"<b>{node_id}</b><br>"
            f"type: {etype}<br>"
            f"degree: {deg}<br>"
            f"<i>{shorten(desc, 300)}</i>"
        )
        net.add_node(
            n_id=node_id,
            label=node_id,
            color=TYPE_COLORS.get(etype, DEFAULT_COLOR),
            size=size,
            title=title,
        )

    # Add edges — width scales with weight, label is the first keyword.
    for src, dst, data in G.edges(data=True):
        try:
            weight = float(data.get("weight", 1.0))
        except (TypeError, ValueError):
            weight = 1.0
        keywords = data.get("keywords", "")
        first_kw = keywords.split(",")[0] if keywords else ""
        desc = data.get("description", "")
        title = (
            f"<b>{src} → {dst}</b><br>"
            f"keywords: {keywords}<br>"
            f"weight: {weight}<br>"
            f"<i>{shorten(desc, 300)}</i>"
        )
        net.add_edge(
            src,
            dst,
            value=weight,
            title=title,
            label=first_kw,
            font={"size": 10, "color": "#aaaaaa", "strokeWidth": 0},
        )

    # Inject a small color legend overlay (top-left).
    legend_items = "".join(
        f'<div style="display:flex;align-items:center;gap:6px;margin:2px 0;">'
        f'<span style="width:14px;height:14px;background:{c};border-radius:50%;display:inline-block;"></span>'
        f'<span>{t} ({type_counts.get(t, 0)})</span></div>'
        for t, c in TYPE_COLORS.items()
        if type_counts.get(t, 0) > 0
    )
    legend_html = (
        '<div style="position:fixed;top:12px;left:12px;background:rgba(30,30,46,0.9);'
        'color:#e0e0e0;padding:10px 14px;border-radius:8px;font-family:sans-serif;'
        'font-size:13px;z-index:9999;border:1px solid #444;">'
        f'<div style="font-weight:bold;margin-bottom:6px;">'
        f'图谱（{G.number_of_nodes()} 节点 / {G.number_of_edges()} 边）</div>'
        f'{legend_items}</div>'
    )

    out_html.parent.mkdir(parents=True, exist_ok=True)
    net.write_html(str(out_html), notebook=False, open_browser=False)

    # Inject legend + UTF-8 charset into the generated HTML.
    html = out_html.read_text(encoding="utf-8")
    if "<meta charset=" not in html.lower():
        html = html.replace("<head>", '<head>\n<meta charset="utf-8">', 1)
    html = html.replace("<body>", f"<body>\n{legend_html}", 1)
    out_html.write_text(html, encoding="utf-8")
    print(f"wrote {out_html.resolve()}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--working-dir", required=True,
                    help="LightRAG working dir containing graph_chunk_entity_relation.graphml")
    ap.add_argument("--out", default="graph.html", help="output HTML path")
    args = ap.parse_args()

    graphml = Path(args.working_dir) / "graph_chunk_entity_relation.graphml"
    if not graphml.exists():
        raise SystemExit(f"graphml not found: {graphml}")
    build_html(graphml, Path(args.out))


if __name__ == "__main__":
    main()
