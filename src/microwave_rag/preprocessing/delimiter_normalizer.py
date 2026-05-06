from __future__ import annotations
import regex as re

_DISPLAY_RE = re.compile(r"\\\[(.+?)\\\]", re.DOTALL)
_INLINE_RE = re.compile(r"\\\((.+?)\\\)", re.DOTALL)


def normalize_delimiters(md: str) -> str:
    """Convert mathpix-style \\[..\\] and \\(..\\) to $$..$$ and $..$

    Display blocks are wrapped onto their own lines with a leading/trailing
    newline so downstream regex anchors work. Inline math is collapsed onto
    one line. Idempotent (re-running is a no-op since `\\[` and `\\(` are gone).
    """
    md = _DISPLAY_RE.sub(lambda m: f"$$\n{m.group(1).strip()}\n$$", md)
    md = _INLINE_RE.sub(lambda m: f"${m.group(1).strip()}$", md)
    return md
