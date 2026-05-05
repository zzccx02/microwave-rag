from __future__ import annotations
import regex as re

_FORMULA_ID_PATTERNS = [
    re.compile(r"\\tag\{([^}]+)\}"),
    re.compile(r"\\eqno\{?\(?([\w.\-]+)\)?\}?"),
    # ASCII or CJK parentheses around id like 3-1, 3.1, A.2
    re.compile(r"[\(（]\s*([0-9A-Za-z]+(?:[.\-][0-9A-Za-z]+)+)\s*[\)）]"),
]
_DISPLAY_BLOCK_RE = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
_EXISTING_COMMENT_RE = re.compile(r"<!--formula-id:[^>]+-->")


def extract_formula_id_from_block(block: str) -> str | None:
    inner = block.strip()
    if inner.startswith("$$") and inner.endswith("$$"):
        inner = inner[2:-2]
    for pat in _FORMULA_ID_PATTERNS:
        m = pat.search(inner)
        if m:
            return m.group(1)
    return None


def normalize_formulas(md: str) -> str:
    """Append `<!--formula-id:X-->` after each $$ block whose id can be parsed.
    Idempotent: skips blocks already followed by a formula-id comment.
    """
    out_parts: list[str] = []
    cursor = 0
    for m in _DISPLAY_BLOCK_RE.finditer(md):
        out_parts.append(md[cursor : m.end()])
        # Check if a formula-id comment already follows
        tail = md[m.end() : m.end() + 80]
        if _EXISTING_COMMENT_RE.match(tail.lstrip()):
            cursor = m.end()
            continue
        fid = extract_formula_id_from_block(m.group(0))
        if fid:
            out_parts.append(f"\n<!--formula-id:{fid}-->")
        cursor = m.end()
    out_parts.append(md[cursor:])
    return "".join(out_parts)
