"""Hand-computed tests for metrics, abstention accounting and bootstrap CIs."""

from __future__ import annotations

import math

import pytest

from gee.catalog import FIELDS
from gee.data import Report
from gee.metrics import (
    CI_METRICS,
    bootstrap_ci,
    counts_dict,
    counts_vector,
    metrics_from_totals,
    per_field_block,
    percentile,
    score_report,
    summarize,
    summary_block,
)
from gee.text import AMBIGUOUS
from gee.types import ABSTAIN, Prediction, abstain_all
from gee.verify import verify

TEXT = (
    "Test: Hemoglobin\n"
    "Value: 13.4\n"
    "Unit: g/dL\n"
    "Reference range: 12.0-16.0\n"
)

# test_name, value, unit, reference_range, collection_date are present;
# abnormal_flag is null; lab_name is ambiguous.
TRUTH = {
    "test_name": "Hemoglobin",
    "value": "13.4",
    "unit": "g/dL",
    "reference_range": "12.0-16.0",
    "abnormal_flag": None,
    "collection_date": "2025-03-14",
    "lab_name": AMBIGUOUS,
}

# A text and truth/predictions for a report in which every field is present.
JUDGED_TEXT = TEXT + "Abnormal flag: high\nCollection date: 2025-03-14\nLaboratory: Northgate Diagnostics\n"

ALL_PRESENT_TRUTH = {
    "test_name": "Hemoglobin",
    "value": "13.4",
    "unit": "g/dL",
    "reference_range": "12.0-16.0",
    "abnormal_flag": "high",
    "collection_date": "2025-03-14",
    "lab_name": "Northgate Diagnostics",
}

ALL_PRESENT_PREDICTIONS = {
    "test_name": Prediction("Hemoglobin", "Test: Hemoglobin"),
    "value": Prediction("13.4", "Value: 13.4"),
    "unit": Prediction("g/dL", "Unit: g/dL"),
    "reference_range": Prediction("12.0-16.0", "Reference range: 12.0-16.0"),
    "abnormal_flag": Prediction("high", "Abnormal flag: high"),
    "collection_date": Prediction("2025-03-14", "Collection date: 2025-03-14"),
    "lab_name": Prediction("Northgate Diagnostics", "Laboratory: Northgate Diagnostics"),
}

RAW_PREDICTIONS = {
    "test_name": Prediction("Hemoglobin", "Test: Hemoglobin"),            # correct + grounded
    "value": Prediction("13.4", "Value: 13.4"),                           # correct + grounded
    "unit": Prediction("mg/dL", "Unit: g/dL"),                            # wrong, not grounded
    "reference_range": ABSTAIN,                                           # missed present field
    "abnormal_flag": ABSTAIN,                                             # correct abstention (null)
    "collection_date": Prediction("2025-03-14", "Collection date: 2025-03-14"),  # fabricated quote
    "lab_name": ABSTAIN,                                                  # correct abstention (ambiguous)
}


def make_report(text: str = TEXT, truth: dict | None = None, noise_level: int = 0, template: str = "key_value", rid: str = "r0000") -> Report:
    full_truth = {name: None for name in FIELDS}
    full_truth.update(truth if truth is not None else TRUTH)
    return Report(id=rid, noise_level=noise_level, template=template, text=text, truth=full_truth)


def make_outcome(predictions: dict, text: str = TEXT, truth: dict | None = None, **kwargs):
    preds = abstain_all()
    preds.update(predictions)
    return score_report(make_report(text=text, truth=truth, **kwargs), preds)


# ---------------------------------------------------------------------------
# The fully hand-computed example
# ---------------------------------------------------------------------------


def test_counts_vector_matches_hand_computation():
    outcome = make_outcome(RAW_PREDICTIONS)
    assert counts_dict(counts_vector(outcome)) == {
        "n_present": 5,
        "n_correct": 3,
        "n_answered": 4,
        "n_covered_present": 4,
        "n_grounded_answers": 2,
        "n_null": 1,
        "n_ambiguous": 1,
        "n_abstained_null": 1,
        "n_abstained_ambiguous": 1,
    }


def test_point_metrics_match_hand_computation():
    block = summary_block([make_outcome(RAW_PREDICTIONS)])
    # collection_date has the right value but fabricated evidence: it counts as
    # correct for accuracy, but not as grounded for citation correctness.
    assert block["accuracy"] == pytest.approx(3 / 5)
    assert block["coverage"] == pytest.approx(4 / 5)
    assert block["accuracy_on_covered"] == pytest.approx(3 / 4)
    assert block["citation_correctness"] == pytest.approx(2 / 4)
    # abstentions: reference_range (present) + abnormal_flag (null) + lab_name (ambiguous)
    assert block["abstain_precision"] == pytest.approx(2 / 3)
    assert block["abstain_recall"] == pytest.approx(2 / 2)
    assert block["abstain_recall_null"] == pytest.approx(1 / 1)
    assert block["abstain_recall_ambiguous"] == pytest.approx(1 / 1)
    assert block["n_reports"] == 1
    assert block["n_items"] == 7


def test_per_field_metrics_match_hand_computation():
    fields = per_field_block([make_outcome(RAW_PREDICTIONS)])

    assert fields["test_name"] == {
        "n_present": 1, "n_answers": 1, "tp": 1, "fp": 0, "fn": 0,
        "precision": 1.0, "recall": 1.0, "f1": 1.0,
    }
    assert fields["value"] == {
        "n_present": 1, "n_answers": 1, "tp": 1, "fp": 0, "fn": 0,
        "precision": 1.0, "recall": 1.0, "f1": 1.0,
    }
    # wrong answer on a present field: one false positive and one false negative
    assert fields["unit"] == {
        "n_present": 1, "n_answers": 1, "tp": 0, "fp": 1, "fn": 1,
        "precision": 0.0, "recall": 0.0, "f1": 0.0,
    }
    # abstention on a present field: no answer, one false negative
    assert fields["reference_range"] == {
        "n_present": 1, "n_answers": 0, "tp": 0, "fp": 0, "fn": 1,
        "precision": None, "recall": 0.0, "f1": 0.0,
    }
    # field whose truth is null: no answer, so precision and recall are undefined
    assert fields["abnormal_flag"] == {
        "n_present": 0, "n_answers": 0, "tp": 0, "fp": 0, "fn": 0,
        "precision": None, "recall": None, "f1": None,
    }
    assert fields["lab_name"] == {
        "n_present": 0, "n_answers": 0, "tp": 0, "fp": 0, "fn": 0,
        "precision": None, "recall": None, "f1": None,
    }
    # right value with a fabricated quote: correct for precision/recall
    # (it is the verifier, not the truth, that rejects this answer)
    assert fields["collection_date"] == {
        "n_present": 1, "n_answers": 1, "tp": 1, "fp": 0, "fn": 0,
        "precision": 1.0, "recall": 1.0, "f1": 1.0,
    }


def test_verifier_changes_metrics_exactly_as_expected():
    report = make_report()
    preds = abstain_all()
    preds.update(RAW_PREDICTIONS)
    outcome = verify(report.text, preds)
    assert set(outcome.rejections) == {"unit", "collection_date"}

    verified = abstain_all()
    verified.update(outcome.predictions)
    block = summary_block([score_report(report, verified)])

    # unit and collection_date are now abstentions: 2 correct answers remain,
    # 2 answers remain, 5 abstentions (2 of them on unanswerable items).
    assert block["accuracy"] == pytest.approx(2 / 5)
    assert block["coverage"] == pytest.approx(2 / 5)
    assert block["accuracy_on_covered"] == pytest.approx(2 / 2)
    assert block["citation_correctness"] == pytest.approx(2 / 2)
    assert block["abstain_precision"] == pytest.approx(2 / 5)
    assert block["abstain_recall"] == pytest.approx(2 / 2)


# ---------------------------------------------------------------------------
# Normalisation and abstention accounting
# ---------------------------------------------------------------------------


def test_alias_and_flag_code_are_correct_when_grounded():
    text = "Test: Hgb\nValue: 13.4\nFlag: N\n"
    truth = {"test_name": "Hemoglobin", "abnormal_flag": "normal", "value": "13.4"}
    outcome = make_outcome(
        {
            "test_name": Prediction("Hgb", "Test: Hgb"),
            "value": Prediction("13.4", "Value: 13.4"),
            "abnormal_flag": Prediction("N", "Flag: N"),
        },
        text=text,
        truth=truth,
    )
    assert outcome.items["test_name"].correct and outcome.items["test_name"].grounded
    assert outcome.items["abnormal_flag"].correct and outcome.items["abnormal_flag"].grounded
    assert outcome.items["value"].correct and outcome.items["value"].grounded


def test_wrong_value_in_verbatim_evidence_is_grounded_but_incorrect():
    text = "Value: 13.4\n"
    outcome = make_outcome(
        {"value": Prediction("12.0", "Value: 13.4")}, text=text,
        truth={"value": "13.4"},
    )
    # "12.0" is not in the quote -> not grounded either
    assert not outcome.items["value"].grounded and not outcome.items["value"].correct

    text = "| normal | 13.4 |\n"
    outcome = make_outcome(
        {"value": Prediction("13.4", "| normal | 13.4 |"), "abnormal_flag": Prediction("normal", "| normal | 13.4 |")},
        text=text, truth={"value": "18.0", "abnormal_flag": None},
    )
    # value: grounded (13.4 is quoted) but wrong against truth
    assert outcome.items["value"].grounded and not outcome.items["value"].correct
    # abnormal_flag: truth is null; answering "normal" can never be correct
    assert outcome.items["abnormal_flag"].grounded and not outcome.items["abnormal_flag"].correct


def test_answer_on_null_or_ambiguous_truth_is_a_false_positive():
    text = JUDGED_TEXT
    truth = dict(ALL_PRESENT_TRUTH, value=AMBIGUOUS, abnormal_flag=None)
    predictions = dict(ALL_PRESENT_PREDICTIONS)
    predictions["abnormal_flag"] = Prediction("high", "Abnormal flag: high")
    predictions["value"] = Prediction("13.4", "Value: 13.4")
    outcome = make_outcome(predictions, text=text, truth=truth)
    fields = per_field_block([outcome])
    assert fields["abnormal_flag"]["n_present"] == 0
    assert fields["abnormal_flag"]["n_answers"] == 1
    assert fields["abnormal_flag"]["tp"] == 0
    assert fields["abnormal_flag"]["fp"] == 1
    assert fields["abnormal_flag"]["precision"] == 0.0
    assert fields["abnormal_flag"]["recall"] is None
    assert fields["abnormal_flag"]["f1"] == 0.0

    assert fields["value"]["n_present"] == 0
    assert fields["value"]["n_answers"] == 1
    assert fields["value"]["fp"] == 1
    assert fields["value"]["precision"] == 0.0

    block = summary_block([outcome])
    assert block["abstain_recall_null"] == 0.0
    assert block["abstain_recall_ambiguous"] == 0.0
    assert block["abstain_recall"] == 0.0


def test_every_field_abstains_on_a_report_with_five_present_and_two_unanswerable_fields():
    truth = dict(ALL_PRESENT_TRUTH, value=AMBIGUOUS, lab_name=None)
    outcome = make_outcome({}, text=JUDGED_TEXT, truth=truth)
    block = summary_block([outcome])
    # every field abstains: 5 on present truth, 2 on unanswerable truth
    assert block["abstain_precision"] == pytest.approx(2 / 7)
    assert block["abstain_recall"] == pytest.approx(1.0)
    assert block["accuracy"] == 0.0
    assert block["coverage"] == 0.0
    assert block["accuracy_on_covered"] is None
    assert block["citation_correctness"] is None


def test_abstain_precision_and_recall_are_none_without_denominators():
    # An all-present, all-correct report: no abstentions and no unanswerable items.
    block = summary_block(
        [make_outcome(ALL_PRESENT_PREDICTIONS, text=JUDGED_TEXT, truth=ALL_PRESENT_TRUTH)]
    )
    assert block["accuracy"] == 1.0
    assert block["coverage"] == 1.0
    assert block["citation_correctness"] == 1.0
    assert block["abstain_precision"] is None
    assert block["abstain_recall"] is None
    assert block["abstain_recall_null"] is None
    assert block["abstain_recall_ambiguous"] is None


# ---------------------------------------------------------------------------
# Bootstrap and grouping
# ---------------------------------------------------------------------------


def test_percentile_linear_interpolation():
    assert percentile([0.0, 10.0], 50) == 5.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 25) == 1.75
    assert percentile([7.0], 97.5) == 7.0
    assert percentile([1.0, 2.0, 3.0], 0) == 1.0
    assert percentile([1.0, 2.0, 3.0], 100) == 3.0


def test_bootstrap_on_single_report_is_degenerate():
    outcome = make_outcome(RAW_PREDICTIONS)
    ci = bootstrap_ci([outcome], n_resamples=50, seed=1)
    point = metrics_from_totals(counts_vector(outcome))
    assert ci["accuracy"] == {"low": pytest.approx(0.6), "high": pytest.approx(0.6), "n_resamples": 50}
    for name in CI_METRICS:
        assert ci[name]["low"] == pytest.approx(point[name])
        assert ci[name]["high"] == pytest.approx(point[name])


def test_bootstrap_is_deterministic_for_a_seed():
    outcomes = []
    for index in range(24):
        predictions = dict(RAW_PREDICTIONS)
        if index % 3 == 0:
            predictions["reference_range"] = Prediction("12.0-16.0", "Reference range: 12.0-16.0")
        if index % 4 == 0:
            predictions["unit"] = Prediction("g/dL", "Unit: g/dL")
        outcomes.append(make_outcome(predictions, rid=f"r{index:04d}"))
    first = bootstrap_ci(outcomes, n_resamples=200, seed=99)
    second = bootstrap_ci(outcomes, n_resamples=200, seed=99)
    assert first == second


def test_bootstrap_ci_brackets_point_estimate_and_uses_percentile_bounds():
    outcomes = []
    for index in range(30):
        predictions = dict(RAW_PREDICTIONS)
        if index % 2 == 0:
            predictions["reference_range"] = Prediction("12.0-16.0", "Reference range: 12.0-16.0")
        if index % 3 == 0:
            predictions["unit"] = Prediction("g/dL", "Unit: g/dL")
        if index % 5 == 0:
            predictions["value"] = ABSTAIN
        outcomes.append(make_outcome(predictions, rid=f"r{index:04d}"))
    point = summary_block(outcomes)
    ci = bootstrap_ci(outcomes, n_resamples=400, seed=5)
    for name in CI_METRICS:
        assert ci[name]["low"] <= point[name] <= ci[name]["high"], name
        assert ci[name]["low"] <= ci[name]["high"]
        assert 0.0 <= ci[name]["low"] and ci[name]["high"] <= 1.0
        assert ci[name]["n_resamples"] == 400


def test_bootstrap_handles_empty_input_and_zero_resamples():
    assert bootstrap_ci([], n_resamples=10, seed=1) == {name: None for name in CI_METRICS}
    out = make_outcome(RAW_PREDICTIONS)
    assert bootstrap_ci([out], n_resamples=0, seed=1) == {name: None for name in CI_METRICS}


def test_summarize_groups_by_noise_and_template():
    outcomes = [
        make_outcome(RAW_PREDICTIONS, noise_level=0, template="table", rid="r0"),
        make_outcome(RAW_PREDICTIONS, noise_level=2, template="table", rid="r1"),
        make_outcome({}, noise_level=2, template="compact", rid="r2"),
    ]
    block = summarize(outcomes, n_resamples=20, bootstrap_seed=7)
    assert set(block) == {"overall", "by_noise", "per_field", "by_template"}
    assert block["overall"]["n_reports"] == 3
    assert set(block["by_noise"]) == {"0", "2"}
    assert block["by_noise"]["0"]["n_reports"] == 1
    assert block["by_noise"]["2"]["n_reports"] == 2
    assert set(block["by_noise"]["2"]["ci"]) == set(CI_METRICS)
    assert set(block["per_field"]["overall"]) == set(FIELDS)
    assert set(block["per_field"]["by_noise"]) == {"0", "2"}
    assert set(block["by_template"]) == {"compact", "table"}
    assert block["by_template"]["table"]["n_reports"] == 2
    # by_noise block equals a direct summary of the noise-2 subset
    direct = summary_block(outcomes[1:])
    for name in ("accuracy", "coverage", "citation_correctness", "abstain_precision", "abstain_recall"):
        assert block["by_noise"]["2"][name] == direct[name]


def test_metrics_from_totals_on_empty_totals_are_none():
    values = metrics_from_totals([0] * 9)
    assert all(value is None for value in values.values())


def test_present_truth_only_accuracy_excludes_unanswerable_fields():
    # 1 present field correct, 2 unanswerable fields correctly abstained.
    outcome = make_outcome(
        {"value": Prediction("13.4", "Value: 13.4")},
        truth={"value": "13.4", "unit": None, "lab_name": AMBIGUOUS},
    )
    block = summary_block([outcome])
    assert block["accuracy"] == pytest.approx(1.0)   # 1 / 1 present field
    assert block["coverage"] == pytest.approx(1.0)
    # the other 6 fields have null/ambiguous truth and are all abstained on
    assert block["abstain_recall"] == pytest.approx(6 / 6)
    assert block["n_items"] == 7
    assert math.isclose(block["abstain_precision"], 6 / 6)
