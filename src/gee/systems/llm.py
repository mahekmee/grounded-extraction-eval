"""LLM extractor behind a client interface, with a deterministic FakeLLM.

``LLMExtractor`` builds a prompt, sends it to an ``LLMClient`` and parses the
JSON reply into predictions.  Two clients exist:

* ``FakeLLM`` - deterministic, offline, rule-based.  It stands in for a model
  only so the pipeline and tests can run without network or keys.  Its numbers
  are a *scripted baseline*, not a model result.
* an OpenAI-compatible client (see ``gee.llm_client``) for real models served
  e.g. by Ollama.
"""

from __future__ import annotations

import json
import re
from typing import Any, Protocol, runtime_checkable

from ..catalog import ALIAS_TO_CANONICAL, FIELDS, LAB_NAMES
from ..text import repair_ocr_text
from ..types import Prediction, PredictionMap, abstain_all
from .base import CandidateSet
from .patterns import (
    COMPACT_FOOTER_RE,
    COMPACT_TEST_RE,
    DEFAULT_TABLE_COLUMNS,
    KV_RE,
    NARRATIVE_RE,
    SEPARATOR_CELL_RE,
)

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

REPORT_START = "<<<REPORT"
REPORT_END = "REPORT>>>"

PROMPT_INSTRUCTIONS = """You are extracting structured fields from a single laboratory report.
The report is synthetic text placed between a start-marker line and an end-marker line below.

Return ONE JSON object and nothing else. It must have exactly these keys:
test_name, value, unit, reference_range, abnormal_flag, collection_date, lab_name

For each key the value is either:
- null, if the field is not stated in the report OR the report gives conflicting values for it; or
- an object {"value": "<extracted value>", "evidence": "<quote>"} where "evidence" is an exact, verbatim substring of the report that contains the value.

Rules:
- Quote evidence exactly as it appears, including any noise, typos or OCR errors; do not clean up the quote.
- For test_name, give the test name as written in the report (aliases are fine).
- For abnormal_flag, give the flag as written (normal/high/low or the single-letter code).
- If the report gives two different results for the same test, set value to null.
- Do not guess and do not use outside knowledge. When in doubt, return null.
- Output the JSON on one line with no markdown fences and no commentary.

Example reply shape:
{"test_name": {"value": "Hemoglobin", "evidence": "Hemoglobin"}, "value": null, "unit": null, "reference_range": null, "abnormal_flag": null, "collection_date": null, "lab_name": null}
"""


def build_prompt(text: str) -> str:
    """Wrap a report in the extraction prompt sent to a client."""
    return f"{PROMPT_INSTRUCTIONS}\n{REPORT_START}\n{text}\n{REPORT_END}\n"


def extract_report_from_prompt(prompt: str) -> str:
    """Recover the exact report text placed between the prompt's markers."""
    start = prompt.index(REPORT_START) + len(REPORT_START)
    end = prompt.rindex(REPORT_END)
    block = prompt[start:end]
    if block.startswith("\n"):
        block = block[1:]
    if block.endswith("\n"):
        block = block[:-1]
    return block


# ---------------------------------------------------------------------------
# Client interface and response parsing
# ---------------------------------------------------------------------------


@runtime_checkable
class LLMClient(Protocol):
    """Minimal chat-completion client: prompt text in, reply text out."""

    model: str

    def complete(self, prompt: str) -> str:  # pragma: no cover - protocol
        ...


class LLMResponseError(ValueError):
    """Raised when a client reply cannot be parsed as the expected JSON."""


def parse_llm_response(raw: str) -> PredictionMap:
    """Parse a model reply into a prediction map (strict shape, lenient text)."""
    if not isinstance(raw, str):
        raise LLMResponseError("response is not text")
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        data: Any = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise LLMResponseError("no JSON object found in response") from None
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise LLMResponseError(f"invalid JSON in response: {exc}") from exc
    if not isinstance(data, dict):
        raise LLMResponseError("response JSON is not an object")

    predictions = abstain_all()
    for name in FIELDS:
        entry = data.get(name)
        if entry is None or not isinstance(entry, dict):
            continue
        value = entry.get("value")
        evidence = entry.get("evidence")
        if value is None or isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            value = str(value)
        if not isinstance(value, str) or not isinstance(evidence, str):
            continue
        value = value.strip()
        if not value or not evidence.strip():
            continue
        predictions[name] = Prediction(value=value, evidence=evidence)
    return predictions


class LLMExtractor:
    """Prompt an ``LLMClient`` for one report and parse its JSON reply."""

    def __init__(self, client: LLMClient, name: str = "llm") -> None:
        self.client = client
        self.name = name
        self.calls = 0
        self.parse_errors = 0

    def extract(self, text: str) -> PredictionMap:
        raw = self.client.complete(build_prompt(text))
        self.calls += 1
        try:
            return parse_llm_response(raw)
        except LLMResponseError:
            self.parse_errors += 1
            return abstain_all()


# ---------------------------------------------------------------------------
# Scripted FakeLLM
# ---------------------------------------------------------------------------

_LABEL_VARIANTS: dict[str, str] = {
    "test": "test_name",
    "test name": "test_name",
    "value": "value",
    "result": "value",
    "unit": "unit",
    "reference range": "reference_range",
    "reference": "reference_range",
    "ref range": "reference_range",
    "abnormal flag": "abnormal_flag",
    "flag": "abnormal_flag",
    "status": "abnormal_flag",
    "collection date": "collection_date",
    "collected": "collection_date",
    "date": "collection_date",
    "laboratory": "lab_name",
    "lab": "lab_name",
    "reporting laboratory": "lab_name",
    "lab name": "lab_name",
}

_COLUMN_VARIANTS: dict[str, str] = {
    "test": "test_name",
    "test name": "test_name",
    "result": "value",
    "value": "value",
    "unit": "unit",
    "reference range": "reference_range",
    "reference": "reference_range",
    "flag": "abnormal_flag",
    "abnormal flag": "abnormal_flag",
    "status": "abnormal_flag",
    "collection date": "collection_date",
    "date": "collection_date",
    "lab": "lab_name",
    "laboratory": "lab_name",
}

_LAB_CANONICAL: dict[str, str] = {name.casefold(): name for name in LAB_NAMES}


def within_one_edit(a: str, b: str) -> bool:
    """True if the optimal-string-alignment edit distance between a and b is <= 1.

    One insertion, deletion, substitution or adjacent transposition is allowed.
    """
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diff = [i for i in range(la) if a[i] != b[i]]
        if len(diff) == 1:
            return True
        if (
            len(diff) == 2
            and diff[1] == diff[0] + 1
            and a[diff[0]] == b[diff[1]]
            and a[diff[1]] == b[diff[0]]
        ):
            return True
        return False
    if la > lb:
        a, b = b, a
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    return a[i:] == b[i + 1 :]


def fuzzy_lookup(word: str, table: dict[str, str]) -> str | None:
    """Exact lookup, else the unique mapped value among keys within one edit."""
    if word in table:
        return table[word]
    hits = {value for key, value in table.items() if within_one_edit(word, key)}
    if len(hits) == 1:
        return next(iter(hits))
    return None


def _resolve_test_surface(surface: str) -> str | None:
    """Keep a correctly spelled test name as written; resolve misspellings."""
    key = surface.strip().casefold()
    if key in ALIAS_TO_CANONICAL:
        return surface.strip()
    return fuzzy_lookup(key, ALIAS_TO_CANONICAL)


def _resolve_lab_surface(surface: str) -> str | None:
    key = surface.strip().rstrip(".").strip().casefold()
    if key in _LAB_CANONICAL:
        return surface.strip().rstrip(".").strip()
    return fuzzy_lookup(key, _LAB_CANONICAL)


def _scripted_tables(reading: list[str], raw: list[str], candidates: CandidateSet) -> None:
    header_map: dict[int, str] | None = None
    for r_line, raw_line in zip(reading, raw):
        line = r_line.strip()
        evidence = raw_line.strip()
        if not (line.startswith("|") and line.endswith("|") and line.count("|") >= 2):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if any(cells) and all(SEPARATOR_CELL_RE.fullmatch(cell) for cell in cells if cell):
            continue
        recognised = [cell for cell in cells if fuzzy_lookup(cell.strip().lower(), _COLUMN_VARIANTS)]
        looks_like_header = len(recognised) >= 2 and not any(
            ch.isdigit() for cell in cells for ch in cell
        )
        if looks_like_header:
            header_map = {}
            for index, cell in enumerate(cells):
                mapped = fuzzy_lookup(cell.strip().lower(), _COLUMN_VARIANTS)
                if mapped:
                    header_map[index] = mapped
            continue
        mapping = dict(DEFAULT_TABLE_COLUMNS)
        if header_map:
            mapping.update(header_map)
        for index, cell in enumerate(cells):
            field_name = mapping.get(index)
            if not field_name or not cell:
                continue
            if field_name == "test_name":
                resolved = _resolve_test_surface(cell)
                if resolved:
                    candidates.add("test_name", resolved, evidence)
            else:
                candidates.add(field_name, cell, evidence)


def _scripted_key_values(reading: list[str], raw: list[str], candidates: CandidateSet) -> None:
    for r_line, raw_line in zip(reading, raw):
        line = r_line.strip()
        evidence = raw_line.strip()
        match = KV_RE.match(line)
        if not match:
            continue
        key, value = match.group(1), match.group(2)
        field_name = fuzzy_lookup(key.strip().lower(), _LABEL_VARIANTS)
        if field_name is None:
            continue
        if field_name == "test_name":
            resolved = _resolve_test_surface(value)
            if resolved:
                candidates.add("test_name", resolved, evidence)
        elif field_name == "lab_name":
            resolved = _resolve_lab_surface(value)
            if resolved:
                candidates.add("lab_name", resolved, evidence)
        else:
            candidates.add(field_name, value.rstrip("."), evidence)


def _scripted_narratives(reading: list[str], raw: list[str], candidates: CandidateSet) -> None:
    for r_line, raw_line in zip(reading, raw):
        line = r_line.strip()
        evidence = raw_line.strip()
        for match in NARRATIVE_RE.finditer(line):
            resolved = _resolve_test_surface(match.group("test"))
            if resolved:
                candidates.add("test_name", resolved, evidence)
            candidates.add("value", match.group("value"), evidence)
            if match.group("unit"):
                candidates.add("unit", match.group("unit"), evidence)
            if match.group("date"):
                candidates.add("collection_date", match.group("date"), evidence)
            paren = match.group("paren")
            if paren:
                for chunk in paren.split(";"):
                    chunk = chunk.strip()
                    if ":" not in chunk:
                        continue
                    key, value = chunk.split(":", 1)
                    field_name = fuzzy_lookup(key.strip().lower(), _LABEL_VARIANTS)
                    if field_name:
                        candidates.add(field_name, value.strip(), evidence)


def _scripted_compact(reading: list[str], raw: list[str], candidates: CandidateSet) -> None:
    for r_line, raw_line in zip(reading, raw):
        line = r_line.strip()
        evidence = raw_line.strip()
        if not line or line.startswith("|"):
            continue
        test_match = COMPACT_TEST_RE.match(line)
        if test_match:
            test = test_match.group("test").strip()
            if fuzzy_lookup(test.lower(), _LABEL_VARIANTS) is not None:
                continue  # a "Key: number" line, handled by the key:value parser
            resolved = _resolve_test_surface(test)
            if resolved:
                candidates.add("test_name", resolved, evidence)
            candidates.add("value", test_match.group("value"), evidence)
            if test_match.group("unit"):
                candidates.add("unit", test_match.group("unit"), evidence)
            if test_match.group("ref"):
                candidates.add("reference_range", test_match.group("ref"), evidence)
            if test_match.group("flag"):
                candidates.add("abnormal_flag", test_match.group("flag"), evidence)
            continue
        footer = COMPACT_FOOTER_RE.match(line)
        if footer:
            candidates.add("collection_date", footer.group("date"), evidence)
            if footer.group("lab"):
                resolved = _resolve_lab_surface(footer.group("lab"))
                if resolved:
                    candidates.add("lab_name", resolved, evidence)
            continue
        resolved = _resolve_lab_surface(line)
        if resolved:
            candidates.add("lab_name", resolved, evidence)


def scripted_extract(text: str) -> PredictionMap:
    """Deterministic rule-based extraction used by :class:`FakeLLM`.

    Steps: repair OCR confusables in a *reading copy* of the text; fuzzy-match
    layout labels and test names (one edit allowed); take values from the
    reading copy while quoting evidence from the raw lines.
    """
    candidates = CandidateSet()
    raw_lines = text.splitlines()
    reading_lines = [repair_ocr_text(line) for line in raw_lines]
    _scripted_tables(reading_lines, raw_lines, candidates)
    _scripted_key_values(reading_lines, raw_lines, candidates)
    _scripted_narratives(reading_lines, raw_lines, candidates)
    _scripted_compact(reading_lines, raw_lines, candidates)
    return candidates.resolve()


class FakeLLM:
    """Offline, deterministic scripted stand-in for a chat model.

    Not a language model: it parses the report block out of the prompt with
    rules and returns JSON in the shape a real model is asked to produce.
    """

    model = "fake-scripted-v1"

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, prompt: str) -> str:
        self.calls += 1
        text = extract_report_from_prompt(prompt)
        predictions = scripted_extract(text)
        payload = {
            name: (None if prediction.abstained else {"value": prediction.value, "evidence": prediction.evidence})
            for name, prediction in predictions.items()
        }
        return json.dumps(payload, ensure_ascii=False)
