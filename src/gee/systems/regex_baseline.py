"""Regex baseline: literal, layout-aware pattern matching without repair.

The baseline knows the four layouts used by the generator (table, narrative,
key:value list, compact) and applies hand-written regular expressions to each
line.  It is deliberately brittle:

* no OCR repair and no fuzzy matching of labels or test names;
* a handful of spelling variants are written out explicitly for labels;
* a field with no match abstains, and a field with two differing matches also
  abstains (conflicting values).

It never sees the template or noise level, only the report text.
"""

from __future__ import annotations

import re

from ..catalog import ALIAS_TO_CANONICAL, LAB_NAMES
from ..types import PredictionMap
from .base import CandidateSet
from .patterns import (
    COMPACT_FOOTER_RE,
    COMPACT_TEST_RE,
    DEFAULT_TABLE_COLUMNS,
    KV_RE,
    NARRATIVE_RE,
    SEPARATOR_CELL_RE,
)

# --- label vocabularies (lower-case, matched with fullmatch) ----------------

_LABEL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("collection_date", re.compile(r"collect(?:ion|ed)?\s*date|collected(?:\s*date)?")),
    ("reference_range", re.compile(r"ref(?:erence|rence)?\s*rang?e|ref(?:erence|rence)?")),
    ("abnormal_flag", re.compile(r"abnormal\s*flag|flag|status")),
    ("lab_name", re.compile(r"(?:reporting\s+)?lab(?:oratory)?(?:\s*name)?")),
    ("test_name", re.compile(r"test(?:\s*name)?")),
    ("value", re.compile(r"value|result")),
    ("unit", re.compile(r"unit")),
)

_COLUMN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("reference_range", re.compile(r"ref\w*(?:\s+rang?e)?")),
    ("abnormal_flag", re.compile(r"flag|abnormal\s*flag|status")),
    ("test_name", re.compile(r"test(?:\s*name)?")),
    ("value", re.compile(r"result|value")),
    ("unit", re.compile(r"unit")),
    ("collection_date", re.compile(r"collect(?:ion|ed)?\s*date|date")),
    ("lab_name", re.compile(r"lab(?:oratory)?")),
)

_LAB_NAMES_CF = {name.casefold() for name in LAB_NAMES}
_TEST_NAMES_CF = set(ALIAS_TO_CANONICAL)


def match_label(key: str) -> str | None:
    """Map a literal key/label such as ``"Reference range"`` to a field name."""
    candidate = key.strip().lower()
    for field_name, pattern in _LABEL_PATTERNS:
        if pattern.fullmatch(candidate):
            return field_name
    return None


def _match_column(cell: str) -> str | None:
    candidate = cell.strip().lower()
    for field_name, pattern in _COLUMN_PATTERNS:
        if pattern.fullmatch(candidate):
            return field_name
    return None


class RegexBaseline:
    """Layout-aware regex extraction with literal evidence lines."""

    name = "regex"

    def extract(self, text: str) -> PredictionMap:
        candidates = CandidateSet()
        self._parse_tables(text, candidates)
        self._parse_key_values(text, candidates)
        self._parse_narratives(text, candidates)
        self._parse_compact(text, candidates)
        return candidates.resolve()

    # -- table ---------------------------------------------------------------

    def _parse_tables(self, text: str, candidates: CandidateSet) -> None:
        header_map: dict[int, str] | None = None
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not (line.startswith("|") and line.endswith("|") and line.count("|") >= 2):
                continue
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if any(cells) and all(SEPARATOR_CELL_RE.fullmatch(cell) for cell in cells if cell):
                continue
            recognised = [cell for cell in cells if _match_column(cell)]
            looks_like_header = len(recognised) >= 2 and not any(
                ch.isdigit() for cell in cells for ch in cell
            )
            if looks_like_header:
                header_map = {}
                for index, cell in enumerate(cells):
                    mapped = _match_column(cell)
                    if mapped:
                        header_map[index] = mapped
                continue
            mapping = dict(DEFAULT_TABLE_COLUMNS)
            if header_map:
                mapping.update(header_map)
            for index, cell in enumerate(cells):
                field_name = mapping.get(index)
                if field_name and cell:
                    candidates.add(field_name, cell, line)

    # -- key: value lists and labelled lines ---------------------------------

    def _parse_key_values(self, text: str, candidates: CandidateSet) -> None:
        for raw_line in text.splitlines():
            line = raw_line.strip()
            match = KV_RE.match(line)
            if not match:
                continue
            key, value = match.group(1), match.group(2)
            field_name = match_label(key)
            if field_name is None:
                continue
            candidates.add(field_name, value.rstrip("."), line)

    # -- narrative sentences -------------------------------------------------

    def _parse_narratives(self, text: str, candidates: CandidateSet) -> None:
        for raw_line in text.splitlines():
            line = raw_line.strip()
            for match in NARRATIVE_RE.finditer(line):
                sentence = match.group(0)
                candidates.add("test_name", match.group("test"), sentence)
                candidates.add("value", match.group("value"), sentence)
                if match.group("unit"):
                    candidates.add("unit", match.group("unit"), sentence)
                if match.group("date"):
                    candidates.add("collection_date", match.group("date"), sentence)
                paren = match.group("paren")
                if paren:
                    for chunk in paren.split(";"):
                        chunk = chunk.strip()
                        if ":" not in chunk:
                            continue
                        key, value = chunk.split(":", 1)
                        field_name = match_label(key)
                        if field_name:
                            candidates.add(field_name, value.strip(), sentence)

    # -- compact lines -------------------------------------------------------

    def _parse_compact(self, text: str, candidates: CandidateSet) -> None:
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("|"):
                continue
            test_match = COMPACT_TEST_RE.match(line)
            if test_match:
                test = test_match.group("test").strip()
                # A key:value line such as "Value: 13.4" matches the compact
                # shape too; labels are handled by the key:value parser.
                if match_label(test) is not None:
                    continue
                if test.casefold() in _TEST_NAMES_CF:
                    candidates.add("test_name", test, line)
                candidates.add("value", test_match.group("value"), line)
                if test_match.group("unit"):
                    candidates.add("unit", test_match.group("unit"), line)
                if test_match.group("ref"):
                    candidates.add("reference_range", test_match.group("ref"), line)
                if test_match.group("flag"):
                    candidates.add("abnormal_flag", test_match.group("flag"), line)
                continue
            footer = COMPACT_FOOTER_RE.match(line)
            if footer:
                candidates.add("collection_date", footer.group("date"), line)
                if footer.group("lab"):
                    candidates.add("lab_name", footer.group("lab").strip(), line)
                continue
            if line.casefold() in _LAB_NAMES_CF:
                candidates.add("lab_name", line, line)


def build() -> RegexBaseline:
    return RegexBaseline()
