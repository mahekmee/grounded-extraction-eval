"""Tests for the regex baseline and the scripted FakeLLM extractor."""

from __future__ import annotations

import pytest

from gee.catalog import FIELDS
from gee.systems import FakeLLM, LLMExtractor, RegexBaseline
from gee.text import canonical_value
from gee.types import Prediction
from gee.verify import is_grounded, verify

TABLE_REPORT = """LABORATORY REPORT
Laboratory: Northgate Diagnostics
Collection date: 2025-03-14

| Test | Result | Unit | Reference range | Flag |
| --- | --- | --- | --- | --- |
| Hemoglobin | 13.4 | g/dL | 12.0-16.0 | normal |
"""

NARRATIVE_REPORT = """Laboratory Report

On 2025-03-14, a Hemoglobin level of 13.4 g/dL was recorded (reference range: 12.0-16.0; flag: normal).
Reporting laboratory: Northgate Diagnostics.
"""

KV_REPORT = """LABORATORY REPORT

Test: Hemoglobin
Value: 13.4
Unit: g/dL
Reference range: 12.0-16.0
Abnormal flag: normal
Collection date: 2025-03-14
Laboratory: Northgate Diagnostics
"""

COMPACT_REPORT = """Lab Report
Hgb: 13.4 g/dL (ref 12.0-16.0) N
Collected 2025-03-14 - Northgate Diagnostics
"""

EXPECTED = {
    "test_name": "Hemoglobin",
    "value": "13.4",
    "unit": "g/dL",
    "reference_range": "12.0-16.0",
    "abnormal_flag": "normal",
    "collection_date": "2025-03-14",
    "lab_name": "Northgate Diagnostics",
}

REPORTS = {
    "table": TABLE_REPORT,
    "narrative": NARRATIVE_REPORT,
    "key_value": KV_REPORT,
    "compact": COMPACT_REPORT,
}


def make_regex() -> RegexBaseline:
    return RegexBaseline()


def make_llm() -> LLMExtractor:
    return LLMExtractor(FakeLLM(), name="llm")


SYSTEMS = [pytest.param(make_regex, id="regex"), pytest.param(make_llm, id="llm_fake")]


@pytest.mark.parametrize("make", SYSTEMS)
@pytest.mark.parametrize("template", sorted(REPORTS))
def test_every_field_extracted_from_clean_reports(make, template):
    text = REPORTS[template]
    predictions = make().extract(text)
    assert set(predictions) == set(FIELDS)
    for name, expected in EXPECTED.items():
        prediction = predictions[name]
        assert not prediction.abstained, f"{name} unexpectedly abstained"
        assert canonical_value(name, prediction.value) == canonical_value(name, expected)
        assert prediction.evidence in text
    outcome = verify(text, predictions)
    assert outcome.rejections == {}


@pytest.mark.parametrize("make", SYSTEMS)
def test_evidence_is_always_verbatim_and_supported(make):
    for report in REPORTS.values():
        predictions = make().extract(report)
        for name, prediction in predictions.items():
            assert isinstance(prediction, Prediction)
            if not prediction.abstained:
                assert prediction.evidence in report, f"{name}: evidence is not a verbatim substring"
                assert is_grounded(report, prediction), name


# ---------------------------------------------------------------------------
# Abstention: missing fields
# ---------------------------------------------------------------------------

KV_MISSING_UNIT = KV_REPORT.replace("Unit: g/dL\n", "")


@pytest.mark.parametrize("make", SYSTEMS)
def test_missing_field_abstains_but_other_fields_are_extracted(make):
    predictions = make().extract(KV_MISSING_UNIT)
    assert predictions["unit"].abstained
    assert not predictions["reference_range"].abstained
    assert canonical_value("value", predictions["value"].value) == "13.4"


@pytest.mark.parametrize("make", SYSTEMS)
def test_missing_compact_footer_abstains_on_date_and_lab(make):
    text = "Lab Report\nHgb: 13.4 g/dL (ref 12.0-16.0) N\n"
    predictions = make().extract(text)
    assert predictions["collection_date"].abstained
    assert predictions["lab_name"].abstained
    assert canonical_value("value", predictions["value"].value) == "13.4"


@pytest.mark.parametrize("make", SYSTEMS)
def test_missing_narrative_lab_line_abstains_on_lab(make):
    text = NARRATIVE_REPORT.replace("Reporting laboratory: Northgate Diagnostics.\n", "")
    predictions = make().extract(text)
    assert predictions["lab_name"].abstained
    assert canonical_value("test_name", predictions["test_name"].value) == "Hemoglobin"
    assert canonical_value("collection_date", predictions["collection_date"].value) == "2025-03-14"


@pytest.mark.parametrize("make", SYSTEMS)
def test_table_with_blank_cells_abstains_on_those_fields(make):
    text = (
        "LABORATORY REPORT\nCollection date: 2025-03-14\n\n"
        "| Test | Result | Unit | Reference range | Flag |\n"
        "| --- | --- | --- | --- | --- |\n"
        "| Hemoglobin | 13.4 |  |  |  |\n"
    )
    predictions = make().extract(text)
    assert predictions["unit"].abstained
    assert predictions["reference_range"].abstained
    assert predictions["abnormal_flag"].abstained
    assert canonical_value("value", predictions["value"].value) == "13.4"
    assert canonical_value("collection_date", predictions["collection_date"].value) == "2025-03-14"


# ---------------------------------------------------------------------------
# Abstention: conflicting values
# ---------------------------------------------------------------------------

KV_CONFLICT = KV_REPORT.replace("Value: 13.4\n", "Value: 13.4\nValue: 15.1\n")


@pytest.mark.parametrize("make", SYSTEMS)
def test_conflicting_values_abstain_on_value_only(make):
    predictions = make().extract(KV_CONFLICT)
    assert predictions["value"].abstained
    for name in ("test_name", "unit", "reference_range", "abnormal_flag", "collection_date", "lab_name"):
        assert not predictions[name].abstained, name


@pytest.mark.parametrize("make", SYSTEMS)
def test_table_with_two_conflicting_rows_abstains_on_value(make):
    text = TABLE_REPORT + "| Hemoglobin | 15.1 | g/dL | 12.0-16.0 | normal |\n"
    predictions = make().extract(text)
    assert predictions["value"].abstained
    assert canonical_value("abnormal_flag", predictions["abnormal_flag"].value) == "normal"
    assert canonical_value("unit", predictions["unit"].value) == "g/dl"


@pytest.mark.parametrize("make", SYSTEMS)
def test_narrative_with_repeat_measurement_abstains_on_value(make):
    text = NARRATIVE_REPORT.replace(
        "Reporting laboratory",
        "A Hemoglobin level of 15.1 g/dL was also recorded (reference range: 12.0-16.0; flag: normal).\n"
        "Reporting laboratory",
    )
    predictions = make().extract(text)
    assert predictions["value"].abstained
    assert canonical_value("test_name", predictions["test_name"].value) == "Hemoglobin"


@pytest.mark.parametrize("make", SYSTEMS)
def test_compact_with_two_conflicting_lines_abstains_on_value(make):
    text = COMPACT_REPORT.replace(
        "Hgb: 13.4 g/dL (ref 12.0-16.0) N\n", "Hgb: 13.4 g/dL (ref 12.0-16.0) N\nHgb: 15.1 g/dL (ref 12.0-16.0) N\n"
    )
    predictions = make().extract(text)
    assert predictions["value"].abstained
    assert predictions["unit"].abstained is False


@pytest.mark.parametrize("make", SYSTEMS)
def test_identical_repeats_are_not_treated_as_conflict(make):
    text = KV_REPORT.replace("Value: 13.4\n", "Value: 13.4\nValue: 13.4\n")
    predictions = make().extract(text)
    assert not predictions["value"].abstained
    assert predictions["value"].value == "13.4"


# ---------------------------------------------------------------------------
# Noise handling: where the two systems differ
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("make", SYSTEMS)
def test_ocr_unit_is_read_differently(make):
    text = "Test: Platelet count\nValue: 200\nUnit: 1O^9/L\nAbnormal flag: normal\n"
    prediction = make().extract(text)["unit"]
    if isinstance(make(), RegexBaseline):
        assert prediction.value == "1O^9/L"  # literal, so wrong against clean truth
    else:
        assert prediction.value == "10^9/L"  # repaired reading


def test_regex_keeps_ocr_value_literally_and_verifier_accepts_it():
    text = "Test: Creatinine\nValue: l.0\nUnit: mg/dL\n"
    prediction = RegexBaseline().extract(text)["value"]
    assert prediction.value == "l.0"
    assert verify(text, {"value": prediction}).rejections == {}


def test_scripted_llm_repairs_ocr_value_but_verifier_rejects_the_repair():
    text = "Test: Creatinine\nValue: l.0\nUnit: mg/dL\n"
    extractor = make_llm()
    prediction = extractor.extract(text)["value"]
    assert prediction.value == "1.0"  # repaired: matches clean truth
    assert prediction.evidence == "Value: l.0"  # raw quote
    outcome = verify(text, extractor.extract(text))
    assert outcome.predictions["value"].abstained
    assert outcome.rejections["value"] == "value_not_in_evidence"


def test_regex_misses_typoed_label_while_scripted_llm_fuzzy_matches():
    text = "Test: Hemoglobin\nValue: 13.4\nRefference range: 12.0-16.0\n"
    assert RegexBaseline().extract(text)["reference_range"].abstained
    assert make_llm().extract(text)["reference_range"].value == "12.0-16.0"


def test_regex_quotes_misspelled_test_name_literally_while_scripted_llm_resolves_it():
    text = "| Test | Result | Unit | Reference range | Flag |\n| --- | --- | --- | --- | --- |\n| Hemoglbin | 13.4 | g/dL | 12.0-16.0 | normal |\n"
    regex_pred = RegexBaseline().extract(text)["test_name"]
    llm_pred = make_llm().extract(text)["test_name"]
    assert regex_pred.value == "Hemoglbin"
    assert llm_pred.value == "Hemoglobin"
    assert llm_pred.evidence in text
    # The literal quote passes the verifier; the resolved canonical name does not.
    assert verify(text, {"test_name": regex_pred}).rejections == {}
    assert verify(text, {"test_name": llm_pred}).rejections == {"test_name": "value_not_in_evidence"}


def test_regex_does_not_recognise_unknown_test_name_in_compact_layout():
    text = "Lab Report\nHemoglbin: 13.4 g/dL (ref 12.0-16.0) N\n"
    assert RegexBaseline().extract(text)["test_name"].abstained
    assert make_llm().extract(text)["test_name"].value == "Hemoglobin"


def test_key_value_lines_are_not_mistaken_for_compact_test_lines():
    # "Value: 13.4" structurally looks like a compact line with test "Value".
    predictions = RegexBaseline().extract(KV_REPORT)
    assert predictions["test_name"].value == "Hemoglobin"
    predictions = make_llm().extract(KV_REPORT)
    assert predictions["test_name"].value == "Hemoglobin"


def test_systems_do_not_read_beyond_the_text():
    import inspect

    assert list(inspect.signature(RegexBaseline.extract).parameters) == ["self", "text"]
    assert list(inspect.signature(LLMExtractor.extract).parameters) == ["self", "text"]


def test_systems_handle_empty_and_garbage_text():
    for make in (make_regex, make_llm):
        for text in ("", "   \n\n", "hello world", "|||\n| a | b |"):
            predictions = make().extract(text)
            assert set(predictions) == set(FIELDS)
