"""Regex patterns describing the four report layouts.

Both systems read the same documented layout grammar; they differ in what
they do with it (the regex baseline matches literally, the scripted LLM
repairs OCR confusables and fuzzy-matches labels and test names first).
"""

from __future__ import annotations

import re

SEPARATOR_CELL_RE = re.compile(r":?-{2,}:?")

#: "Key: value" line, e.g. "Reference range: 12.0-16.0".
KV_RE = re.compile(r"^([A-Za-z][A-Za-z /_-]{1,40}):\s*(.+?)\s*$")

#: Narrative sentence (first or repeating):
#:   On 2025-03-14, a Hemoglobin level of 13.4 g/dL was recorded (reference range: 12.0-16.0; flag: normal).
#:   A Hemoglobin level of 15.1 g/dL was also recorded (reference range: 12.0-16.0; flag: normal).
NARRATIVE_RE = re.compile(
    r"(?:On (?P<date>\d{4}-\d{2}-\d{2}), )?"
    r"(?:A|An|a|an) (?P<test>[A-Za-z][A-Za-z0-9 ]*?) level of (?P<value>[0-9]+(?:\.[0-9]+)?)"
    r"(?: (?P<unit>%|[A-Za-z0-9][A-Za-z0-9/%^]+))?"
    r" (?:was|is) (?:also )?(?:recorded|measured|reported)"
    r"(?: \((?P<paren>[^)]*)\))?\."
)

#: Compact test line: "Hgb: 13.4 g/dL (ref 12.0-16.0) N".
#: A flag code is a single N/H/L; a unit is "%" or at least two characters.
COMPACT_TEST_RE = re.compile(
    r"^(?P<test>[A-Za-z][A-Za-z0-9 ]*?): (?P<value>[0-9]+(?:\.[0-9]+)?)"
    r"(?: (?P<unit>%|[A-Za-z0-9][A-Za-z0-9/%^]+))?"
    r"(?: \(ref (?P<ref>[0-9.]+-[0-9.]+)\))?"
    r"(?: (?P<flag>[NHL]))?$"
)

#: Compact footer: "Collected 2025-03-14 - Northgate Diagnostics".
COMPACT_FOOTER_RE = re.compile(r"^Collected (?P<date>\d{4}-\d{2}-\d{2})(?: - (?P<lab>.+))?$")

#: Table column order used when a header row is missing or unrecognised.
DEFAULT_TABLE_COLUMNS: dict[int, str] = {
    0: "test_name",
    1: "value",
    2: "unit",
    3: "reference_range",
    4: "abnormal_flag",
}
