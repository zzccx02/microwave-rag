from __future__ import annotations
import regex as re

# Match $..$ but not \$ (escaped) and not $$..$$
_INLINE_DOLLAR_RE = re.compile(r"(?<!\\)(?<!\$)\$(?!\$)([^$\n]+?)(?<!\\)\$(?!\$)")
_DISPLAY_BLOCK_RE = re.compile(r"\$\$(?:[^$]|\$(?!\$))+?\$\$", re.DOTALL)


def _balance_display_blocks(text: str) -> str:
    """If $$ count is odd, append closing $$ at end of paragraph."""
    if text.count("$$") % 2 == 0:
        return text
    # Find last $$ and look for next blank line; if none, append.
    parts = text.split("\n\n")
    fixed: list[str] = []
    for p in parts:
        if p.count("$$") % 2 == 1:
            p = p + "\n$$"
        fixed.append(p)
    return "\n\n".join(fixed)


def _balance_inline_dollars(text: str) -> str:
    """For each non-empty line, if number of unescaped $ is odd
    (excluding $$ blocks), close the trailing one at end of paragraph."""
    out_lines: list[str] = []
    for line in text.splitlines():
        # Skip lines that are part of $$ block (caller balances first)
        if line.strip().startswith("$$") or line.strip().endswith("$$"):
            out_lines.append(line)
            continue
        # Replace escaped \$ to placeholder
        tmp = line.replace(r"\$", "\x00")
        # Remove $$ pairs (already balanced)
        tmp_no_block = re.sub(r"\$\$", "", tmp)
        if tmp_no_block.count("$") % 2 == 1:
            line = line + "$"
        out_lines.append(line)
    return "\n".join(out_lines)


def _normalize_inline_whitespace(text: str) -> str:
    """Collapse double spaces inside inline formulas, preserving content."""
    def repl(m: re.Match) -> str:
        inner = re.sub(r"\s+", " ", m.group(1)).strip()
        return f"${inner}$"
    return _INLINE_DOLLAR_RE.sub(repl, text)


def clean_md(text: str) -> str:
    text = _balance_display_blocks(text)
    text = _balance_inline_dollars(text)
    text = _normalize_inline_whitespace(text)
    return text
