"""Tests for the deterministic citation verifier."""

from __future__ import annotations

from gee.catalog import FIELDS
from gee.types import ABSTAIN, Prediction, abstain_all
from gee.verify import (
    REASON_EMPTY,
    REASON_NOT_VERBATIM,
    REASON_VALUE_NOT_IN_EVIDENCE,
    check_prediction,
    is_grounded,
    verify,
)

REPORT = (
    "LABORATORY REPORT\n"
    "Laboratory: Northgate Diagnostics\n"
    "Collection date: 2025-03-14\n"
    "\n"
    "| Test | Result | Unit | Reference range | Flag |\n"
    "| --- | --- | --- | --- | --- |\n"
    "| Hemoglobin | 13.4 | g/dL | 12.0-16.0 | normal |\n"
)


def test_accepts_verbatim_evidence_containing_the_value():
    pred = Prediction("13.4", "| Hemoglobin | 13.4 | g/dL | 12.0-16.0 | normal |")
    assert check_prediction(REPORT, pred) == (True, None)
    assert is_grounded(REPORT, pred)


def test_rejects_fabricated_evidence_and_forces_abstain():
    pred = Prediction("13.4", "Hemoglobin was 13.4 g/dL on 2025-03-14.")
    ok, reason = check_prediction(REPORT, pred)
    assert not ok and reason == REASON_NOT_VERBATIM

    predictions = abstain_all()
    predictions["value"] = pred
    outcome = verify(REPORT, predictions)
    assert outcome.predictions["value"] == ABSTAIN
    assert outcome.rejections == {"value": REASON_NOT_VERBATIM}
    assert outcome.n_rejected == 1


def test_rejects_evidence_taken_from_another_report():
    other = REPORT.replace("13.4", "9.9")
    pred = Prediction("9.9", "| Hemoglobin | 9.9 | g/dL | 12.0-16.0 | normal |")
    ok, reason = check_prediction(REPORT, pred)
    assert not ok and reason == REASON_NOT_VERBATIM
    assert check_prediction(other, pred) == (True, None)


def test_rejects_evidence_that_does_not_contain_the_value():
    pred = Prediction("14.2", "| Hemoglobin | 13.4 | g/dL | 12.0-16.0 | normal |")
    ok, reason = check_prediction(REPORT, pred)
    assert not ok and reason == REASON_VALUE_NOT_IN_EVIDENCE


def test_evidence_must_be_verbatim_not_reflowed():
    # Whitespace inside the quote differs from the report -> not verbatim.
    pred = Prediction("13.4", "| Hemoglobin |  13.4  | g/dL | 12.0-16.0 | normal |")
    ok, reason = check_prediction(REPORT, pred)
    assert not ok and reason == REASON_NOT_VERBATIM
    # A quote spanning the line break is not a substring either.
    broken = Prediction("13.4", "Hemoglobin |\n13.4")
    assert check_prediction(REPORT, broken)[1] == REASON_NOT_VERBATIM


def test_value_containment_is_checked_after_light_normalisation():
    # Case differences are fine.
    assert check_prediction(REPORT, Prediction("NORMAL", "| Hemoglobin | 13.4 | g/dL | 12.0-16.0 | normal |"))[0]
    # En dash / extra whitespace in the value are fine.
    assert check_prediction(REPORT, Prediction("12.0\u201316.0", "| 12.0-16.0 |"))[0]
    assert check_prediction(REPORT, Prediction(" 13.4 ", "13.4"))[0]


def test_verifier_does_not_repair_ocr_or_typos():
    text = "| Hgb | l3.4 | g/dL | 12.0-16.0 | n0rmal |"
    # Semantically right, literally absent -> rejected.
    assert check_prediction(text, Prediction("13.4", "| Hgb | l3.4 | g/dL | 12.0-16.0 | n0rmal |")) == (
        False,
        REASON_VALUE_NOT_IN_EVIDENCE,
    )
    assert check_prediction(text, Prediction("normal", "n0rmal"))[1] == REASON_VALUE_NOT_IN_EVIDENCE
    # Literal transcription passes, even though it disagrees with the clean truth.
    assert check_prediction(text, Prediction("l3.4", "| l3.4 |"))[0]


def test_verifier_does_not_expand_test_aliases():
    text = "| Hgb | 13.4 | g/dL | 12.0-16.0 | normal |"
    assert check_prediction(text, Prediction("Hemoglobin", text))[1] == REASON_VALUE_NOT_IN_EVIDENCE
    assert check_prediction(text, Prediction("Hgb", text))[0]


def test_empty_value_or_evidence_is_rejected():
    assert check_prediction(REPORT, Prediction("13.4", None))[1] == REASON_EMPTY
    assert check_prediction(REPORT, Prediction("", "13.4"))[1] == REASON_EMPTY
    assert check_prediction(REPORT, Prediction("13.4", ""))[1] == REASON_EMPTY
    assert check_prediction(REPORT, Prediction("   ", "13.4"))[1] == REASON_EMPTY


def test_abstention_stays_abstention_without_rejection():
    predictions = abstain_all()
    outcome = verify(REPORT, predictions)
    assert outcome.predictions == {f: ABSTAIN for f in FIELDS}
    assert outcome.rejections == {}


def test_grounding_is_not_correctness():
    # As a prediction for `value` this is wrong (the result is 13.4), but the
    # quoted reference range is verbatim and contains the predicted string.
    pred = Prediction("12.0-16.0", "| 12.0-16.0 |")
    assert check_prediction(REPORT, pred) == (True, None)


def test_containment_is_plain_substring_containment():
    # Documented looseness: "13" is contained in "13.4".
    assert check_prediction(REPORT, Prediction("13", "13.4"))[0]


def test_verify_preserves_accepted_predictions_and_fills_missing_fields():
    pred = Prediction("13.4", "| Hemoglobin | 13.4 | g/dL | 12.0-16.0 | normal |")
    outcome = verify(REPORT, {"value": pred, "unit": Prediction("mmol/L", "Unit: mmol/L")})
    assert outcome.predictions["value"] == pred
    assert outcome.predictions["unit"] == ABSTAIN
    assert outcome.rejections == {"unit": REASON_NOT_VERBATIM}
    for name in FIELDS:
        assert name in outcome.predictions
        if name not in ("value",):
            assert outcome.predictions[name] == ABSTAIN
