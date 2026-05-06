from microwave_rag.preprocessing.md_cleaner import clean_md
from microwave_rag.preprocessing.formula_normalizer import (
    normalize_formulas,
    extract_formula_id_from_block,
)
from microwave_rag.preprocessing.structure_parser import parse_structure, SectionNode
from microwave_rag.preprocessing.delimiter_normalizer import normalize_delimiters
from microwave_rag.preprocessing.heading_leveler import normalize_heading_levels
from microwave_rag.preprocessing.orphan_id_binder import bind_orphan_ids


def prepare_md(text: str) -> str:
    """End-to-end mathpix → normalized markdown.

    Order matters:
      1. delimiters: \\[..\\] → $$..$$, \\(..\\) → $..$
      2. heading levels: shift so root is `#`
      3. clean_md: balance unmatched $/$$, collapse whitespace
      4. normalize_formulas: attach <!--formula-id:X--> via \\tag/\\eqno/parens
      5. bind_orphan_ids: handle (X.Y.Z): orphan lines after tag-less blocks
    """
    text = normalize_delimiters(text)
    text = normalize_heading_levels(text)
    text = clean_md(text)
    text = normalize_formulas(text)
    text = bind_orphan_ids(text)
    return text


__all__ = [
    "clean_md",
    "normalize_formulas",
    "extract_formula_id_from_block",
    "parse_structure",
    "SectionNode",
    "normalize_delimiters",
    "normalize_heading_levels",
    "bind_orphan_ids",
    "prepare_md",
]
