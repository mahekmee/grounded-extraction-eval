"""Tests for the LLM prompt/response layer and the scripted FakeLLM."""

from __future__ import annotations

import json

import pytest

from gee.catalog import FIELDS
from gee.systems import FakeLLM, LLMExtractor, LLMResponseError
from gee.systems.llm import (
    REPORT_END,
    REPORT_START,
    build_prompt,
    extract_report_from_prompt,
    fuzzy_lookup,
    parse_llm_response,
    scripted_extract,
    within_one_edit,
)
from gee.types import ABSTAIN, abstain_all

REPORT = "Test: Hemoglobin\nValue: 13.4\nUnit: g/dL\nLaboratory: Northgate Diagnostics\n"


# ---------------------------------------------------------------------------
# Prompt round trip
# ---------------------------------------------------------------------------


def test_prompt_contains_instructions_and_markers():
    prompt = build_prompt(REPORT)
    assert REPORT in prompt
    assert REPORT_START in prompt and REPORT_END in prompt
    for field in FIELDS:
        assert field in prompt
    assert "verbatim" in prompt.lower()
    assert "null" in prompt.lower()


def test_report_is_recovered_exactly_from_the_prompt():
    for text in (REPORT, "line1\n\nline3\n", "| a | 13.4 |\n| b | 15.1 |", "trailing spaces   "):
        assert extract_report_from_prompt(build_prompt(text)) == text


def test_report_with_marker_like_content_is_not_confused_with_the_literal_marker():
    text = "Note: >>> arrows and REPORT text\nValue: 13.4\n"
    assert extract_report_from_prompt(build_prompt(text)) == text
    # The literal marker strings appear only once in the prompt (the wrapper).
    prompt = build_prompt(text)
    assert prompt.count(REPORT_START) == 1
    assert prompt.count(REPORT_END) == 1


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------


def test_parse_plain_json_response():
    raw = json.dumps(
        {
            "test_name": {"value": "Hemoglobin", "evidence": "Test: Hemoglobin"},
            "value": {"value": "13.4", "evidence": "Value: 13.4"},
            "unit": None,
            "reference_range": None,
            "abnormal_flag": None,
            "collection_date": None,
            "lab_name": {"value": "Northgate Diagnostics", "evidence": "Laboratory: Northgate Diagnostics"},
        }
    )
    predictions = parse_llm_response(raw)
    assert set(predictions) == set(FIELDS)
    assert predictions["value"].value == "13.4"
    assert predictions["value"].evidence == "Value: 13.4"
    assert predictions["unit"] == ABSTAIN
    assert predictions["lab_name"].value == "Northgate Diagnostics"


def test_parse_fenced_json_and_surrounding_text():
    payload = {"value": {"value": "13.4", "evidence": "13.4"}}
    fenced = "```json\n" + json.dumps(payload) + "\n```"
    assert parse_llm_response(fenced)["value"].value == "13.4"
    chatty = "Here is the JSON:\n" + json.dumps(payload) + "\nHope this helps."
    assert parse_llm_response(chatty)["value"].value == "13.4"


def test_parse_accepts_json_numbers_as_values():
    raw = json.dumps({"value": {"value": 13.4, "evidence": "13.4"}, "unit": {"value": 7, "evidence": "7"}})
    predictions = parse_llm_response(raw)
    assert predictions["value"].value == "13.4"
    assert predictions["unit"].value == "7"


def test_parse_ignores_malformed_entries_without_failing_the_whole_reply():
    raw = json.dumps(
        {
            "value": {"value": "13.4", "evidence": "13.4"},
            "unit": "g/dL",  # not an object
            "lab_name": {"value": "", "evidence": "x"},
            "test_name": {"value": "Hemoglobin"},  # no evidence
            "collection_date": {"value": True, "evidence": "true"},
            "unknown_field": {"value": "x", "evidence": "x"},
        }
    )
    predictions = parse_llm_response(raw)
    assert predictions["value"].value == "13.4"
    for name in ("unit", "lab_name", "test_name", "collection_date"):
        assert predictions[name] == ABSTAIN
    assert "unknown_field" not in predictions


@pytest.mark.parametrize("raw", ["", "not json at all", "[1, 2, 3]", "{broken", None])
def test_parse_rejects_unusable_replies(raw):
    with pytest.raises(LLMResponseError):
        parse_llm_response(raw)  # type: ignore[arg-type]


def test_llm_extractor_returns_abstain_all_on_parse_error():
    class GarbageClient:
        model = "garbage"

        def complete(self, prompt: str) -> str:
            return "I cannot do that."

    extractor = LLMExtractor(GarbageClient())
    predictions = extractor.extract(REPORT)
    assert predictions == abstain_all()
    assert extractor.parse_errors == 1
    assert extractor.calls == 1


# ---------------------------------------------------------------------------
# FakeLLM
# ---------------------------------------------------------------------------


def test_fake_llm_is_deterministic_and_reports_calls():
    client = FakeLLM()
    first = client.complete(build_prompt(REPORT))
    second = client.complete(build_prompt(REPORT))
    assert first == second
    assert client.calls == 2
    assert client.model == "fake-scripted-v1"


def test_fake_llm_reply_is_valid_json_with_all_fields():
    reply = FakeLLM().complete(build_prompt(REPORT))
    data = json.loads(reply)
    assert set(data) == set(FIELDS)
    assert data["value"] == {"value": "13.4", "evidence": "Value: 13.4"}
    assert data["abnormal_flag"] is None
    assert data["collection_date"] is None


def test_llm_extractor_with_fake_llm_end_to_end():
    extractor = LLMExtractor(FakeLLM())
    predictions = extractor.extract(REPORT)
    assert predictions["value"].value == "13.4"
    assert predictions["lab_name"].value == "Northgate Diagnostics"
    assert predictions["unit"].value == "g/dL"
    assert predictions["test_name"].value == "Hemoglobin"
    assert predictions["reference_range"] == ABSTAIN
    assert extractor.calls == 1
    assert extractor.parse_errors == 0


def test_scripted_extract_repairs_ocr_confusables_in_values_and_labels():
    text = "Test: Hemoglobin\nValue: l3.4\nUnit: 1O^9/L\nAbnorma1 flag: n0rmal\nCollecti0n date: 2O25-O3-l4\n"
    predictions = scripted_extract(text)
    assert predictions["value"].value == "13.4"
    assert predictions["unit"].value == "10^9/L"
    assert predictions["abnormal_flag"].value == "normal"
    assert predictions["collection_date"].value == "2025-03-14"
    # evidence is always the raw line
    assert predictions["value"].evidence == "Value: l3.4"


def test_scripted_extract_leaves_unrepairable_typo_as_literal_reading():
    text = "Test: Hemoglobin\nValue: 13.4\nAbnormal flag: noraml\n"
    predictions = scripted_extract(text)
    assert predictions["abnormal_flag"].value == "noraml"


# ---------------------------------------------------------------------------
# Edit-distance helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ("flag", "flag", True),
        ("flaag", "flag", True),  # insertion
        ("flg", "flag", True),  # deletion
        ("falg", "flag", True),  # transposition
        ("flab", "flag", True),  # substitution
        ("unit", "unnit", True),
        ("flag", "date", False),
        ("lab", "flag", False),
        ("hgb", "platelet count", False),
        ("hemoglobin", "hemoglobinn", True),
    ],
)
def test_within_one_edit(a, b, expected):
    assert within_one_edit(a, b) is expected
    assert within_one_edit(b, a) is expected


def test_fuzzy_lookup_requires_a_unique_candidate_mapping():
    table = {"alt": "ALT", "plt": "Platelet count"}
    assert fuzzy_lookup("alt", table) == "ALT"
    # "lt" is one deletion away from both "alt" and "plt" -> ambiguous, no resolution.
    assert fuzzy_lookup("lt", table) is None
    assert fuzzy_lookup("zzzzz", table) is None
    # Several keys mapping to the same value are not ambiguous.
    table = {"hgb": "Hemoglobin", "hb": "Hemoglobin", "plt": "Platelet count"}
    assert fuzzy_lookup("hgb", table) == "Hemoglobin"
    assert fuzzy_lookup("hg", table) == "Hemoglobin"  # 1 edit from hgb and hb? no: hg->hgb/hb both -> same value
