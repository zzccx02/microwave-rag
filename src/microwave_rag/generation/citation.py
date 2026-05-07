from __future__ import annotations
import regex as re


_EXPLICIT_CHUNK_RE = re.compile(r"\[chunk:\s*([0-9A-Za-z._]+)\s*\]")
_SECTION_REF_RE = re.compile(r"第\s*\d+\s*章[^。\n]{0,40}")

# Internal markers injected by the chunking pipeline (formula-id, prev-formulas
# overlap markers). Useful for retrieval/citation logic but should never be
# shown to end users.
_INTERNAL_MARKER_RE = re.compile(r"<!--(?:formula-id|prev-formulas)[^>]*-->\s*")


def _clean_content(content: str) -> str:
    """Strip pipeline-internal HTML comments before user-facing display."""
    return _INTERNAL_MARKER_RE.sub("", content).strip()


def _make_snippet(content: str, max_chars: int = 1500) -> str:
    """User-facing short excerpt. Default 1500 chars covers a typical full chunk
    (target_tokens=800, max=1500 per spec §6.2) so most snippets are uncut."""
    s = _clean_content(content)
    if len(s) <= max_chars:
        return s
    return s[:max_chars] + "…"


def extract_citations(
    answer: str,
    provenance: list[dict],
    chunks_by_id: dict[str, dict],
) -> list[dict]:
    """Return a deduped, ordered list of citations with snippets.

    Strategy:
      1. Look for explicit `[chunk: <id>]` markers in answer; map each to provenance.
      2. Look for section-name fragments in answer; match against provenance section_paths.
      3. If neither yields any hits, return the entire provenance list (best-effort).
    """
    cited_ids: list[str] = []

    # 1. Explicit markers
    for m in _EXPLICIT_CHUNK_RE.finditer(answer):
        cid = m.group(1)
        if cid not in cited_ids:
            cited_ids.append(cid)

    # 2. Section-name match (if no explicit markers)
    if not cited_ids:
        section_mentions = list(_SECTION_REF_RE.findall(answer))
        for mention in section_mentions:
            for p in provenance:
                path_str = " ".join(p["section_path"])
                # rough containment: answer mentions a section node from path
                for node in p["section_path"]:
                    if node and node in mention and p["chunk_id"] not in cited_ids:
                        cited_ids.append(p["chunk_id"])
                        break

    # 3. Fallback: all provenance
    if not cited_ids:
        cited_ids = [p["chunk_id"] for p in provenance]

    # Build output, dedupe, preserve order
    by_id = {p["chunk_id"]: p for p in provenance}
    out: list[dict] = []
    seen: set[str] = set()
    for cid in cited_ids:
        if cid in seen:
            continue
        seen.add(cid)
        prov = by_id.get(cid)
        if not prov:
            continue
        chunk = chunks_by_id.get(cid, {})
        raw_content = chunk.get("content", "")
        out.append({
            "chunk_id": cid,
            "section_path": prov["section_path"],
            # Short excerpt for compact contexts (PPT cards, mobile, etc.)
            "snippet": _make_snippet(raw_content, max_chars=1500),
            # Full content with internal markers stripped — for the verifier UI
            # where the user wants to read the cited passage in full.
            "content": _clean_content(raw_content),
        })
    return out
