from __future__ import annotations
import regex as re

_HEADING_RE = re.compile(r"^(\#{1,6})(\s+)(.*?)\s*$", re.MULTILINE)


def normalize_heading_levels(md: str) -> str:
    """Shift heading levels so the shallowest heading becomes a single `#`.

    If the document already starts at level 1 (or has no headings), return as-is.
    Idempotent: a second pass finds min_level == 1 and is a no-op.
    """
    levels = [len(m.group(1)) for m in _HEADING_RE.finditer(md)]
    if not levels:
        return md
    min_level = min(levels)
    if min_level == 1:
        return md
    shift = min_level - 1

    def _shift(m: re.Match) -> str:
        new_hashes = "#" * (len(m.group(1)) - shift)
        return f"{new_hashes}{m.group(2)}{m.group(3)}"

    return _HEADING_RE.sub(_shift, md)
