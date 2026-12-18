"""Closed lexicon of synthetic lab tests, laboratories, labels and fields.

Everything in the evaluation draws from this small, fixed vocabulary so that
normalisation rules are explicit and shared between the data generator, the
systems and the metrics.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Analyte:
    """One synthetic lab test with its printed unit and reference interval."""

    name: str                 # canonical test name (what truth stores)
    aliases: tuple[str, ...]  # abbreviations that may appear in report text
    unit: str
    low: float
    high: float
    decimals: int             # decimals used for values and reference bounds


ANALYTES: tuple[Analyte, ...] = (
    Analyte("Hemoglobin", ("Hgb", "Hb"), "g/dL", 12.0, 16.0, 1),
    Analyte("White blood cell count", ("WBC",), "10^9/L", 4.0, 11.0, 1),
    Analyte("Platelet count", ("PLT",), "10^9/L", 150, 400, 0),
    Analyte("Glucose", ("Glu",), "mg/dL", 70, 99, 0),
    Analyte("Creatinine", ("Cr",), "mg/dL", 0.6, 1.1, 1),
    Analyte("Sodium", ("Na",), "mmol/L", 135, 145, 0),
    Analyte("Potassium", ("K",), "mmol/L", 3.5, 5.0, 1),
    Analyte("TSH", (), "mIU/L", 0.4, 4.0, 1),
    Analyte("HbA1c", ("A1c",), "%", 4.0, 6.4, 1),
    Analyte("ALT", ("SGPT",), "U/L", 7, 56, 0),
)

LAB_NAMES: tuple[str, ...] = (
    "Northgate Diagnostics",
    "Meridian Clinical Labs",
    "Cedar Point Laboratory",
    "Lakeside Reference Lab",
    "Summit Health Labs",
    "Harborview Diagnostics",
)

#: The seven fields every system must produce a prediction for.
FIELDS: tuple[str, ...] = (
    "test_name",
    "value",
    "unit",
    "reference_range",
    "abnormal_flag",
    "collection_date",
    "lab_name",
)

#: Fields that the generator may leave out of a report.
AUX_FIELDS: tuple[str, ...] = (
    "unit",
    "reference_range",
    "abnormal_flag",
    "collection_date",
    "lab_name",
)

FLAGS: tuple[str, ...] = ("normal", "high", "low")

#: Single-letter flag codes used by the compact template.
FLAG_SHORTHAND: dict[str, str] = {"normal": "N", "high": "H", "low": "L"}
FLAG_FROM_SHORTHAND: dict[str, str] = {v.casefold(): k for k, v in FLAG_SHORTHAND.items()}

#: Maps a case-folded test name or alias to its canonical name.
ALIAS_TO_CANONICAL: dict[str, str] = {}
for _a in ANALYTES:
    ALIAS_TO_CANONICAL[_a.name.casefold()] = _a.name
    for _alias in _a.aliases:
        ALIAS_TO_CANONICAL[_alias.casefold()] = _a.name

#: Surface forms (case-folded) that OCR repair must leave untouched because
#: they legitimately contain digits or confusable-looking letters.
PROTECTED_TOKENS: frozenset[str] = frozenset(ALIAS_TO_CANONICAL)

TEMPLATES: tuple[str, ...] = ("table", "narrative", "key_value", "compact")
