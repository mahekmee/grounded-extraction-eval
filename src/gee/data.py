"""Seeded generator of synthetic lab-report-style text with ground truth.

Design
------
* Each report picks one analyte, a true value (normal / low / high), a
  collection date and a laboratory, then renders one of four templates.
* Ground truth is **derived from the lines that survive** line dropping:
  zero occurrences -> ``None`` (missing), one distinct value -> that value,
  two or more distinct values -> ``"ambiguous"``.
* Missing fields: about 30% of reports omit one auxiliary field.
* Conflicting values: about 20% of reports repeat the same test with a
  different value in the same abnormal class, so only ``value`` conflicts.
* Noise levels: 0 = clean; 1 = character noise (typos and OCR-like swaps);
  2 = stronger character noise plus randomly dropped droppable lines.

Everything is driven by one ``random.Random(seed)``; the generator is pure,
deterministic and has no dependencies outside the standard library.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from .catalog import (
    ANALYTES,
    AUX_FIELDS,
    FIELDS,
    FLAG_SHORTHAND,
    LAB_NAMES,
    TEMPLATES,
    Analyte,
)
from .text import AMBIGUOUS, DIGIT_TO_LETTER, LETTER_TO_DIGIT, TOKEN_PATTERN

DEFAULT_SEED = 42
DEFAULT_N = 300

#: Probability that a report deliberately omits one auxiliary field.
P_MISSING_FIELD = 0.30
#: Probability that a report contains a second, conflicting value for the test.
P_CONFLICT_VALUE = 0.20

#: At noise level 2 each droppable line is dropped with this probability ...
P_DROP_LINE = 0.22
#: ... but never more than this many lines per report.
MAX_LINE_DROPS = 2

#: Character-noise settings per noise level: (per-token probability, max events).
CHAR_NOISE_PARAMS: dict[int, tuple[float, int]] = {
    0: (0.0, 0),
    1: (0.05, 2),
    2: (0.10, 4),
}

NARRATIVE_VERBS = ("recorded", "measured", "reported")
NARRATIVE_REPEAT_VERBS = (
    "also recorded",
    "also measured",
    "also reported",
    "separately recorded",
)

_DATE_START = date(2024, 1, 1)
_DATE_END = date(2025, 12, 31)

_TOKEN_RE = re.compile(TOKEN_PATTERN)
_DIGIT_CONFUSABLES = "0158"


@dataclass
class Line:
    """One rendered line plus the ground-truth values it is evidence for."""

    text: str
    droppable: bool = False
    #: ``(field, value)`` pairs evidenced by this line; a conflicting line
    #: carries two pairs for the same field.
    carries: list[tuple[str, str]] = field(default_factory=list)


@dataclass
class Report:
    """A single synthetic report, its ground truth and generation metadata."""

    id: str
    noise_level: int
    template: str
    text: str
    truth: dict[str, str | None]
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "noise_level": self.noise_level,
            "template": self.template,
            "text": self.text,
            "truth": self.truth,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Report":
        return cls(
            id=data["id"],
            noise_level=data["noise_level"],
            template=data["template"],
            text=data["text"],
            truth=dict(data["truth"]),
            meta=dict(data.get("meta", {})),
        )


# ---------------------------------------------------------------------------
# Value sampling
# ---------------------------------------------------------------------------


def _format(value: float, decimals: int) -> str:
    return f"{value:.{decimals}f}"


def format_reference_range(analyte: Analyte) -> str:
    return f"{_format(analyte.low, analyte.decimals)}-{_format(analyte.high, analyte.decimals)}"


def _flag_for(analyte: Analyte, value: float) -> str:
    if value < analyte.low:
        return "low"
    if value > analyte.high:
        return "high"
    return "normal"


def _sample_value(analyte: Analyte, cls: str, rng: random.Random) -> float:
    """Draw a rounded value in the requested abnormal class."""
    step = 10.0 ** (-analyte.decimals)
    if cls == "normal":
        lo, hi = analyte.low, analyte.high
    elif cls == "low":
        lo, hi = max(step, analyte.low * 0.55), analyte.low - step
    else:
        lo, hi = analyte.high + step, analyte.high * 1.5
    for _ in range(50):
        value = round(rng.uniform(lo, hi), analyte.decimals)
        if cls == "normal":
            value = min(max(value, analyte.low), analyte.high)
        if _flag_for(analyte, value) == cls:
            return value
    # Deterministic fallback that is always in the requested class.
    return {"normal": analyte.low, "low": max(step, analyte.low - step), "high": analyte.high + step}[cls]


def _sample_decoy(analyte: Analyte, true_value: float, cls: str, rng: random.Random) -> float:
    """Draw a different value that belongs to the same abnormal class."""
    for _ in range(50):
        candidate = _sample_value(analyte, cls, rng)
        if candidate != true_value:
            return candidate
    # Adjacent step within the same class as a deterministic fallback.
    step = 10.0 ** (-analyte.decimals)
    direction = -1.0 if cls != "low" else 1.0
    candidate = round(true_value + direction * 2 * step, analyte.decimals)
    if cls == "normal":
        candidate = min(max(candidate, analyte.low), analyte.high)
        if candidate == true_value:
            candidate = min(max(true_value + 2 * step, analyte.low), analyte.high)
    return candidate


def _sample_date(rng: random.Random) -> str:
    span = (_DATE_END - _DATE_START).days
    return (_DATE_START + timedelta(days=rng.randint(0, span))).isoformat()


def _display_name(analyte: Analyte, rng: random.Random) -> str:
    """Canonical name or one of its aliases, chosen uniformly."""
    choices = (analyte.name, *analyte.aliases)
    return choices[rng.randrange(len(choices))]


def _article(word: str, capitalize: bool = False) -> str:
    article = "an" if word[:1].lower() in "aeiou" else "a"
    return article.capitalize() if capitalize else article


# ---------------------------------------------------------------------------
# Template renderers
# ---------------------------------------------------------------------------


@dataclass
class _Entry:
    test_display: str
    test_canonical: str
    value: str
    unit: str | None
    reference_range: str | None
    flag: str | None            # canonical: normal / high / low
    verb: str                   # used by the narrative template


def _render_table(entries: list[_Entry], lab: str | None, collected: str | None) -> list[Line]:
    lines = [Line("LABORATORY REPORT", droppable=True)]
    if lab is not None:
        lines.append(Line(f"Laboratory: {lab}", droppable=True, carries=[("lab_name", lab)]))
    if collected is not None:
        lines.append(
            Line(f"Collection date: {collected}", droppable=True, carries=[("collection_date", collected)])
        )
    lines.append(Line(""))
    lines.append(Line("| Test | Result | Unit | Reference range | Flag |", droppable=True))
    lines.append(Line("| --- | --- | --- | --- | --- |", droppable=True))
    for e in entries:
        cells = [e.test_display, e.value, e.unit or "", e.reference_range or "", e.flag or ""]
        carries = [("test_name", e.test_canonical), ("value", e.value)]
        if e.unit is not None:
            carries.append(("unit", e.unit))
        if e.reference_range is not None:
            carries.append(("reference_range", e.reference_range))
        if e.flag is not None:
            carries.append(("abnormal_flag", e.flag))
        lines.append(Line("| " + " | ".join(cells) + " |", carries=carries))
    return lines


def _narrative_sentence(e: _Entry, collected: str | None, repeat: bool) -> str:
    value_part = f"{e.value} {e.unit}" if e.unit else e.value
    bits = []
    if e.reference_range is not None:
        bits.append(f"reference range: {e.reference_range}")
    if e.flag is not None:
        bits.append(f"flag: {e.flag}")
    paren = f" ({'; '.join(bits)})" if bits else ""
    if repeat:
        return f"A repeat measurement {e.verb} {_article(e.test_display)} {e.test_display} level of {value_part}{paren}."
    if collected is not None:
        return f"On {collected}, {_article(e.test_display)} {e.test_display} level of {value_part} was {e.verb}{paren}."
    return f"{_article(e.test_display, capitalize=True)} {e.test_display} level of {value_part} was {e.verb}{paren}."


def _render_narrative(entries: list[_Entry], lab: str | None, collected: str | None) -> list[Line]:
    parts = [_narrative_sentence(entries[0], collected, repeat=False)]
    for e in entries[1:]:
        parts.append(_narrative_sentence(e, collected, repeat=True))
    carries: list[tuple[str, str]] = []
    if collected is not None:
        carries.append(("collection_date", collected))
    for e in entries:
        carries.append(("test_name", e.test_canonical))
        carries.append(("value", e.value))
        if e.unit is not None:
            carries.append(("unit", e.unit))
        if e.reference_range is not None:
            carries.append(("reference_range", e.reference_range))
        if e.flag is not None:
            carries.append(("abnormal_flag", e.flag))
    lines = [Line("Laboratory Report", droppable=True), Line("")]
    lines.append(Line(" ".join(parts), carries=carries))
    if lab is not None:
        lines.append(Line(f"Reporting laboratory: {lab}.", droppable=True, carries=[("lab_name", lab)]))
    return lines


def _render_key_value(entries: list[_Entry], lab: str | None, collected: str | None) -> list[Line]:
    e = entries[0]
    lines = [
        Line("LABORATORY REPORT", droppable=True),
        Line(""),
        Line(f"Test: {e.test_display}", carries=[("test_name", e.test_canonical)]),
    ]
    for entry in entries:
        lines.append(Line(f"Value: {entry.value}", droppable=True, carries=[("value", entry.value)]))
    if e.unit is not None:
        lines.append(Line(f"Unit: {e.unit}", droppable=True, carries=[("unit", e.unit)]))
    if e.reference_range is not None:
        lines.append(
            Line(
                f"Reference range: {e.reference_range}",
                droppable=True,
                carries=[("reference_range", e.reference_range)],
            )
        )
    if e.flag is not None:
        lines.append(Line(f"Abnormal flag: {e.flag}", droppable=True, carries=[("abnormal_flag", e.flag)]))
    if collected is not None:
        lines.append(
            Line(f"Collection date: {collected}", droppable=True, carries=[("collection_date", collected)])
        )
    if lab is not None:
        lines.append(Line(f"Laboratory: {lab}", droppable=True, carries=[("lab_name", lab)]))
    return lines


def _compact_test_line(e: _Entry) -> str:
    line = f"{e.test_display}: {e.value}"
    if e.unit:
        line += f" {e.unit}"
    if e.reference_range:
        line += f" (ref {e.reference_range})"
    if e.flag:
        line += f" {FLAG_SHORTHAND[e.flag]}"
    return line


def _render_compact(entries: list[_Entry], lab: str | None, collected: str | None) -> list[Line]:
    lines = [Line("Lab Report", droppable=True)]
    for e in entries:
        carries = [("test_name", e.test_canonical), ("value", e.value)]
        if e.unit is not None:
            carries.append(("unit", e.unit))
        if e.reference_range is not None:
            carries.append(("reference_range", e.reference_range))
        if e.flag is not None:
            carries.append(("abnormal_flag", e.flag))
        lines.append(Line(_compact_test_line(e), carries=carries))
    if collected is not None and lab is not None:
        lines.append(
            Line(
                f"Collected {collected} - {lab}",
                droppable=True,
                carries=[("collection_date", collected), ("lab_name", lab)],
            )
        )
    elif collected is not None:
        lines.append(Line(f"Collected {collected}", droppable=True, carries=[("collection_date", collected)]))
    elif lab is not None:
        lines.append(Line(lab, droppable=True, carries=[("lab_name", lab)]))
    return lines


def _render(template: str, entries: list[_Entry], lab: str | None, collected: str | None) -> list[Line]:
    if template == "table":
        return _render_table(entries, lab, collected)
    if template == "narrative":
        return _render_narrative(entries, lab, collected)
    if template == "key_value":
        return _render_key_value(entries, lab, collected)
    if template == "compact":
        return _render_compact(entries, lab, collected)
    raise ValueError(f"unknown template: {template!r}")


# ---------------------------------------------------------------------------
# Character noise
# ---------------------------------------------------------------------------


def _ocr_digit_to_letter(token: str, rng: random.Random) -> str | None:
    positions = [i for i, ch in enumerate(token) if ch in _DIGIT_CONFUSABLES]
    if not positions:
        return None
    i = rng.choice(positions)
    return token[:i] + DIGIT_TO_LETTER[token[i]] + token[i + 1 :]


def _ocr_letter_to_digit(token: str, rng: random.Random) -> str | None:
    positions = [i for i, ch in enumerate(token) if ch in LETTER_TO_DIGIT]
    if not positions:
        return None
    i = rng.choice(positions)
    return token[:i] + LETTER_TO_DIGIT[token[i]] + token[i + 1 :]


def _typo(token: str, rng: random.Random) -> str:
    """One deletion, adjacent transposition or duplication."""
    kind = rng.choice(("delete", "transpose", "duplicate"))
    if kind == "delete":
        i = rng.randrange(len(token))
        return token[:i] + token[i + 1 :]
    if kind == "transpose":
        pairs = [i for i in range(len(token) - 1) if token[i] != token[i + 1]]
        if not pairs:
            i = rng.randrange(len(token) - 1)
        else:
            i = rng.choice(pairs)
        return token[:i] + token[i + 1] + token[i] + token[i + 2 :]
    i = rng.randrange(len(token))
    return token[: i + 1] + token[i] + token[i + 1 :]


def mutate_token(token: str, rng: random.Random) -> str | None:
    """Return one noisy version of ``token``, or ``None`` if not eligible."""
    letters = sum(1 for ch in token if ch.isalpha())
    digits = sum(1 for ch in token if ch.isdigit())
    numeric_dominant = digits > 0 and digits >= letters
    if numeric_dominant:
        # Numbers and dates only receive OCR-like digit -> letter swaps.
        return _ocr_digit_to_letter(token, rng)
    if len(token) < 2:
        return None
    if len(token) >= 3 and rng.random() < 0.6:
        candidate = _typo(token, rng)
        return candidate if candidate != token else None
    candidate = _ocr_letter_to_digit(token, rng)
    if candidate is not None:
        return candidate
    if len(token) >= 3:
        candidate = _typo(token, rng)
        return candidate if candidate != token else None
    return None


def apply_char_noise(text: str, level: int, rng: random.Random) -> tuple[str, int]:
    """Apply seeded typos / OCR swaps; returns ``(noisy_text, n_events)``."""
    probability, max_events = CHAR_NOISE_PARAMS[level]
    events = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal events
        token = match.group(0)
        if events >= max_events or rng.random() >= probability:
            return token
        candidate = mutate_token(token, rng)
        if candidate is None or candidate == token:
            return token
        events += 1
        return candidate

    noisy = _TOKEN_RE.sub(replace, text)
    return noisy, events


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------


def derive_truth(lines: list[Line]) -> dict[str, str | None]:
    """Derive ground truth from the lines that survive noise."""
    truth: dict[str, str | None] = {}
    for name in FIELDS:
        distinct: list[str] = []
        for line in lines:
            for field_name, value in line.carries:
                if field_name == name and value not in distinct:
                    distinct.append(value)
        if not distinct:
            truth[name] = None
        elif len(distinct) == 1:
            truth[name] = distinct[0]
        else:
            truth[name] = AMBIGUOUS
    return truth


def _generate_one(rng: random.Random, noise_level: int, template: str) -> Report:
    analyte = rng.choice(ANALYTES)
    value_class = rng.choices(("normal", "low", "high"), weights=(0.60, 0.20, 0.20))[0]
    true_value = _sample_value(analyte, value_class, rng)
    flag = _flag_for(analyte, true_value)
    collected = _sample_date(rng)
    lab = rng.choice(LAB_NAMES)
    test_display = _display_name(analyte, rng)

    missing_field = rng.choice(AUX_FIELDS) if rng.random() < P_MISSING_FIELD else None
    conflict = rng.random() < P_CONFLICT_VALUE

    unit = None if missing_field == "unit" else analyte.unit
    reference_range = None if missing_field == "reference_range" else format_reference_range(analyte)
    report_flag = None if missing_field == "abnormal_flag" else flag
    report_date = None if missing_field == "collection_date" else collected
    report_lab = None if missing_field == "lab_name" else lab

    entries = [
        _Entry(
            test_display=test_display,
            test_canonical=analyte.name,
            value=_format(true_value, analyte.decimals),
            unit=unit,
            reference_range=reference_range,
            flag=report_flag,
            verb=rng.choice(NARRATIVE_VERBS),
        )
    ]
    if conflict:
        decoy = _sample_decoy(analyte, true_value, flag, rng)
        entries.append(
            _Entry(
                test_display=test_display,
                test_canonical=analyte.name,
                value=_format(decoy, analyte.decimals),
                unit=unit,
                reference_range=reference_range,
                flag=report_flag,
                verb=rng.choice(NARRATIVE_REPEAT_VERBS),
            )
        )

    lines = _render(template, entries, report_lab, report_date)

    # Level 2 only: drop droppable lines (seeded, at most MAX_LINE_DROPS).
    lines_dropped = 0
    if noise_level >= 2:
        kept: list[Line] = []
        for line in lines:
            if line.droppable and lines_dropped < MAX_LINE_DROPS and rng.random() < P_DROP_LINE:
                lines_dropped += 1
                continue
            kept.append(line)
        lines = kept

    text = "\n".join(line.text for line in lines)
    text, char_events = apply_char_noise(text, noise_level, rng)
    truth = derive_truth(lines)

    meta = {
        "intended_missing_field": missing_field,
        "intended_conflict_value": conflict,
        "char_noise_events": char_events,
        "lines_dropped": lines_dropped,
    }
    return Report(id="", noise_level=noise_level, template=template, text=text, truth=truth, meta=meta)


def _balanced(items: tuple[str, ...], count: int, rng: random.Random) -> list[str]:
    seq = [items[i % len(items)] for i in range(count)]
    rng.shuffle(seq)
    return seq


def generate_dataset(n: int = DEFAULT_N, seed: int = DEFAULT_SEED) -> list[Report]:
    """Generate ``n`` synthetic reports, balanced over noise levels and templates."""
    if n < 0:
        raise ValueError("n must be non-negative")
    rng = random.Random(seed)
    base, remainder = divmod(n, 3)
    level_counts = [base + (1 if level < remainder else 0) for level in range(3)]

    reports: list[Report] = []
    for level, count in enumerate(level_counts):
        for template in _balanced(TEMPLATES, count, rng):
            reports.append(_generate_one(rng, level, template))

    rng.shuffle(reports)
    for index, report in enumerate(reports):
        report.id = f"r{index:04d}"
    return reports


# ---------------------------------------------------------------------------
# JSONL + SHA-256 persistence
# ---------------------------------------------------------------------------


def dataset_to_jsonl(reports: list[Report]) -> str:
    return "".join(json.dumps(r.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n" for r in reports)


def save_dataset(reports: list[Report], data_dir: str | Path) -> tuple[Path, Path, str]:
    """Write ``dataset.jsonl`` and ``dataset.sha256``; return paths and hash."""
    directory = Path(data_dir)
    directory.mkdir(parents=True, exist_ok=True)
    jsonl_path = directory / "dataset.jsonl"
    payload = dataset_to_jsonl(reports).encode("utf-8")
    jsonl_path.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    sha_path = directory / "dataset.sha256"
    sha_path.write_bytes(f"{digest}  {jsonl_path.name}\n".encode("utf-8"))
    return jsonl_path, sha_path, digest


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_dataset(path: str | Path) -> list[Report]:
    reports: list[Report] = []
    with Path(path).open("r", encoding="utf-8", newline="\n") as handle:
        for line in handle:
            if line.strip():
                reports.append(Report.from_dict(json.loads(line)))
    return reports
