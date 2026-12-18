"""Tests for shared normalisation and OCR-repair helpers."""

from __future__ import annotations

import pytest

from gee.text import (
    AMBIGUOUS,
    canonical_value,
    normalize_surface,
    repair_ocr_text,
    repair_ocr_token,
    truth_status,
)


def test_normalize_surface_folds_case_and_whitespace():
    assert normalize_surface("  Northgate   Diagnostics ") == "northgate diagnostics"
    assert normalize_surface("Hemoglobin") == normalize_surface("HEMOGLOBIN")


def test_normalize_surface_unifies_dashes_and_unicode():
    assert normalize_surface("12.0\u201316.0") == "12.0-16.0"
    assert normalize_surface("12.0\u201416.0") == "12.0-16.0"
    assert normalize_surface("１２.０－１６.０") == "12.0-16.0"  # NFKC full-width forms


def test_normalize_surface_does_not_repair_typos_or_ocr():
    assert normalize_surface("l3.4") == "l3.4"
    assert normalize_surface("Hemoglbin") == "hemoglbin"
    assert normalize_surface("l3.4") != normalize_surface("13.4")


def test_canonical_value_maps_test_aliases_to_canonical_names():
    assert canonical_value("test_name", "Hgb") == "Hemoglobin"
    assert canonical_value("test_name", "hemoglobin") == "Hemoglobin"
    assert canonical_value("test_name", "WBC") == "White blood cell count"
    assert canonical_value("test_name", "SGPT") == "ALT"
    assert canonical_value("test_name", "HbA1c") == "HbA1c"
    assert canonical_value("test_name", "A1c") == "HbA1c"


def test_canonical_value_maps_flag_shorthand_and_ignores_case():
    assert canonical_value("abnormal_flag", "N") == "normal"
    assert canonical_value("abnormal_flag", "h") == "high"
    assert canonical_value("abnormal_flag", "L") == "low"
    assert canonical_value("abnormal_flag", "Normal.") == "normal"


def test_canonical_value_for_other_fields_is_surface_normalisation():
    assert canonical_value("unit", "G/DL") == "g/dl"
    assert canonical_value("reference_range", "12.0\u201316.0") == "12.0-16.0"
    assert canonical_value("lab_name", "Northgate Diagnostics.") == "northgate diagnostics"


def test_truth_status():
    assert truth_status(None) == "null"
    assert truth_status(AMBIGUOUS) == "ambiguous"
    assert truth_status("13.4") == "present"


@pytest.mark.parametrize(
    ("noisy", "repaired"),
    [
        ("1O.5", "10.5"),
        ("l3.4", "13.4"),
        ("1O^9/L", "10^9/L"),
        ("2O25-O3-l4", "2025-03-14"),
        ("n0rmal", "normal"),
        ("N0rmal", "Normal"),
        ("mmo1/L", "mmol/L"),
        ("5ummit", "summit"),
        ("1ab", "lab"),
        ("Rep0rt", "Report"),
    ],
)
def test_repair_ocr_token_undoes_confusable_swaps(noisy, repaired):
    assert repair_ocr_token(noisy) == repaired


@pytest.mark.parametrize("token", ["HbA1c", "A1c", "Lab", "Report", "13.4", "N", "H", "L"])
def test_repair_ocr_token_leaves_clean_or_protected_tokens_alone(token):
    assert repair_ocr_token(token) == token


def test_repair_ocr_text_only_touches_tokens():
    assert repair_ocr_text("On 2O25-03-14, level of l3.4 g/dL (n0rmal)") == (
        "On 2025-03-14, level of 13.4 g/dL (normal)"
    )
