from __future__ import annotations
import regex as re


_EXPLICIT_CHUNK_RE = re.compile(r"\[chunk:\s*([0-9A-Za-z._]+)\s*\]")
_SECTION_REF_RE = re.compile(r"第\s*\d+\s*章[^。\n]{0,40}")

# Internal markers injected by the chunking pipeline (formula-id, prev-formulas
# overlap markers). Useful for retrieval/citation logic but should never be
# shown to end users.
_INTERNAL_MARKER_RE = re.compile(r"<!--(?:formula-id|prev-formulas)[^>]*-->\s*")

# Mathpix outputs sometimes emit display blocks glued to surrounding Chinese
# text (e.g. "由有源麦克斯韦方程$$\n\\nabla..." or "$$$$" between two formulas).
# Markdown parsers (incl. KaTeX in streamlit / VSCode preview) require display
# blocks to be surrounded by blank lines, otherwise they fall back to inline
# rendering and the LaTeX shows as raw text.
_GLUED_OPEN_DOLLAR_RE = re.compile(r"(?<![\n\r$])(?<!\\)(\$\$)")
_GLUED_CLOSE_DOLLAR_RE = re.compile(r"(\$\$)(?![\n\r$])")
_ADJACENT_DOLLARS_RE = re.compile(r"\$\$\$\$")
# Two `$$` separated only by whitespace+single-newline (no blank line between).
# Strict markdown parsers want a blank line; this catches `$$\n$$`, `$$  \n  $$` etc.
_BLOCK_TOUCHING_BLOCK_RE = re.compile(r"\$\$\s+\$\$")
_MULTI_BLANK_RE = re.compile(r"\n{3,}")


def _normalize_math_blocks(text: str) -> str:
    """Ensure every $$ display block is surrounded by blank lines so markdown
    renderers (KaTeX) recognize it. Idempotent."""
    # First, split adjacent $$$$ (one formula's closing $$ glued to next's opening)
    text = _ADJACENT_DOLLARS_RE.sub("$$\n\n$$", text)
    # Insert blank line before any $$ glued to non-newline (e.g. Chinese text)
    text = _GLUED_OPEN_DOLLAR_RE.sub(r"\n\n\1", text)
    # Insert blank line after any $$ glued to non-newline
    text = _GLUED_CLOSE_DOLLAR_RE.sub(r"\1\n\n", text)
    # Force a blank line between two consecutive $$ delimiters that are only
    # whitespace-separated. This catches `closing $$ \n opening $$` cases that
    # the OPEN/CLOSE rules above miss because both sides are already at a
    # newline boundary. This regex also matches the contents of intentional
    # `$$ formula $$` blocks, which is OK for our cleanup goal: when a block
    # contains real content (more than whitespace), `\s+` cannot bridge it
    # because non-whitespace characters break the match.
    text = _BLOCK_TOUCHING_BLOCK_RE.sub("$$\n\n$$", text)
    # Collapse runs of 3+ blank lines back to 2
    text = _MULTI_BLANK_RE.sub("\n\n", text)
    return text


def _clean_content(content: str) -> str:
    """Strip pipeline-internal HTML comments and normalize math-block spacing
    so KaTeX renders correctly (display blocks need blank lines around `$$`).
    """
    s = _INTERNAL_MARKER_RE.sub("", content)
    s = _normalize_math_blocks(s)
    return s.strip()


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
