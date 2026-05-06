from __future__ import annotations
import regex as re

_BLOCK_RE = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
_ORPHAN_ID_RE = re.compile(
    r"\A\s*[\(（]\s*([0-9A-Za-z]+(?:[.\-][0-9A-Za-z]+)+)\s*[\)）]\s*:?\s*$",
    re.MULTILINE,
)
_EXISTING_COMMENT_RE = re.compile(r"<!--formula-id:[^>]+-->")


def bind_orphan_ids(md: str) -> str:
    """Find tag-less $$..$$ blocks followed by an orphan (X.Y.Z) line, and
    inject <!--formula-id:X-->. Leaves the orphan line in place (it's still
    visible to readers; downstream chunking ignores comments).

    Run AFTER normalize_formulas so already-tagged blocks have their comment
    and are skipped.
    """
    out_parts: list[str] = []
    cursor = 0
    for m in _BLOCK_RE.finditer(md):
        out_parts.append(md[cursor:m.end()])
        # Slice from end-of-block onwards
        tail = md[m.end():]
        # If a formula-id comment immediately follows (after only whitespace), skip
        if _EXISTING_COMMENT_RE.match(tail.lstrip()):
            cursor = m.end()
            continue
        # Look for an orphan ID line within the next ~120 chars
        window = tail[:120]
        # Strip any leading blank lines, then check if the first non-blank line
        # is exactly a parenthesised id (with optional trailing colon)
        stripped = window.lstrip("\n \t")
        first_line_end = stripped.find("\n")
        first_line = stripped if first_line_end < 0 else stripped[:first_line_end]
        match = _ORPHAN_ID_RE.match(first_line.strip())
        if match:
            fid = match.group(1)
            out_parts.append(f"\n<!--formula-id:{fid}-->")
        cursor = m.end()
    out_parts.append(md[cursor:])
    return "".join(out_parts)
