"""Scoring rules, per-field metrics, abstention metrics and bootstrap CIs.

All metrics are ratios of per-report counts, so the report is the natural
unit for the bootstrap: resampling reports keeps the seven fields of a report
together and respects correlation between them.

Definitions (for a set of reports, e.g. one noise level):

* present truth   - ground truth is a value (not null, not "ambiguous").
* unanswerable    - ground truth is null or "ambiguous"; the correct behaviour
  is to abstain.
* accuracy        - correct answers / present-truth items.  Abstaining or
  answering wrongly on a present item both count as incorrect.
* coverage        - non-abstained answers / present-truth items.
* accuracy_on_covered - correct answers / non-abstained answers on present
  items ("selective accuracy": how accurate the system is when it commits).
* citation_correctness - grounded non-abstained answers / all non-abstained
  answers.  An answer is grounded when the verifier's check passes (verbatim
  evidence containing the normalised value).  Wrong-but-grounded answers
  count as grounded.
* abstain_precision - abstentions on unanswerable items / all abstentions.
* abstain_recall  - abstentions on unanswerable items / unanswerable items.
* per-field precision - correct answers / all answers given for that field
  (answers on null/ambiguous truth are never correct and count as false
  positives).  recall - correct answers / present-truth items for that field
  (identical to field-level accuracy); F1 is their harmonic mean.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from .catalog import FIELDS
from .data import Report
from .text import canonical_value, truth_status
from .types import PredictionMap
from .verify import is_grounded

DEFAULT_BOOTSTRAP_RESAMPLES = 1000
DEFAULT_BOOTSTRAP_SEED = 12345

#: Metrics that receive bootstrap confidence intervals.
CI_METRICS: tuple[str, ...] = (
    "accuracy",
    "coverage",
    "accuracy_on_covered",
    "citation_correctness",
    "abstain_precision",
    "abstain_recall",
)

#: Metrics summarised by :func:`summarize_block`.
SUMMARY_METRICS: tuple[str, ...] = (
    "accuracy",
    "coverage",
    "accuracy_on_covered",
    "citation_correctness",
    "abstain_precision",
    "abstain_recall",
    "abstain_recall_null",
    "abstain_recall_ambiguous",
)

#: Order of the per-report count vector used by the bootstrap.
_VECTOR_FIELDS: tuple[str, ...] = (
    "n_present",
    "n_correct",
    "n_answered",
    "n_covered_present",
    "n_grounded_answers",
    "n_null",
    "n_ambiguous",
    "n_abstained_null",
    "n_abstained_ambiguous",
)


# ---------------------------------------------------------------------------
# Outcome of scoring one report against one prediction map
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ItemOutcome:
    field: str
    truth: str | None
    status: str                 # "present" | "null" | "ambiguous"
    abstained: bool
    correct: bool               # correct answer on a present-truth item
    grounded: bool              # non-abstain answer passing the verifier check


@dataclass(frozen=True)
class ReportOutcome:
    report_id: str
    noise_level: int
    template: str
    items: dict[str, ItemOutcome]


def score_report(report: Report, predictions: PredictionMap) -> ReportOutcome:
    """Score one report's raw predictions (no verifier applied here)."""
    items: dict[str, ItemOutcome] = {}
    for name in FIELDS:
        truth = report.truth.get(name)
        status = truth_status(truth)
        prediction = predictions[name]
        abstained = prediction.abstained
        correct = (
            status == "present"
            and not abstained
            and canonical_value(name, prediction.value or "") == canonical_value(name, truth or "")
        )
        grounded = (not abstained) and is_grounded(report.text, prediction)
        items[name] = ItemOutcome(
            field=name,
            truth=truth,
            status=status,
            abstained=abstained,
            correct=correct,
            grounded=grounded,
        )
    return ReportOutcome(
        report_id=report.id,
        noise_level=report.noise_level,
        template=report.template,
        items=items,
    )


# ---------------------------------------------------------------------------
# Counts and point estimates
# ---------------------------------------------------------------------------


def counts_vector(outcome: ReportOutcome) -> tuple[int, ...]:
    """Per-report contribution to every metric as a fixed-order integer tuple."""
    n_present = n_correct = n_answered = n_covered = n_grounded = 0
    n_null = n_ambiguous = n_abs_null = n_abs_amb = 0
    for item in outcome.items.values():
        if item.status == "present":
            n_present += 1
            if not item.abstained:
                n_covered += 1
            if item.correct:
                n_correct += 1
        elif item.status == "null":
            n_null += 1
            if item.abstained:
                n_abs_null += 1
        else:
            n_ambiguous += 1
            if item.abstained:
                n_abs_amb += 1
        if not item.abstained:
            n_answered += 1
            if item.grounded:
                n_grounded += 1
    return (
        n_present,
        n_correct,
        n_answered,
        n_covered,
        n_grounded,
        n_null,
        n_ambiguous,
        n_abs_null,
        n_abs_amb,
    )


def _div(numerator: float, denominator: float) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def metrics_from_totals(totals: Sequence[int]) -> dict[str, float | None]:
    """Compute every summary metric from summed count vectors."""
    (
        n_present,
        n_correct,
        n_answered,
        n_covered,
        n_grounded,
        n_null,
        n_ambiguous,
        abs_null,
        abs_amb,
    ) = totals
    abs_unans = abs_null + abs_amb
    n_unans = n_null + n_ambiguous
    total_abstained = (n_present - n_covered) + abs_unans
    return {
        "accuracy": _div(n_correct, n_present),
        "coverage": _div(n_covered, n_present),
        "accuracy_on_covered": _div(n_correct, n_covered),
        "citation_correctness": _div(n_grounded, n_answered),
        "abstain_precision": _div(abs_unans, total_abstained),
        "abstain_recall": _div(abs_unans, n_unans),
        "abstain_recall_null": _div(abs_null, n_null),
        "abstain_recall_ambiguous": _div(abs_amb, n_ambiguous),
    }


def _totals(outcomes: Iterable[ReportOutcome]) -> list[int]:
    totals = [0] * len(_VECTOR_FIELDS)
    for outcome in outcomes:
        for index, value in enumerate(counts_vector(outcome)):
            totals[index] += value
    return totals


def counts_dict(totals: Sequence[int]) -> dict[str, int]:
    return dict(zip(_VECTOR_FIELDS, totals))


def summary_block(outcomes: Sequence[ReportOutcome]) -> dict[str, Any]:
    """Point estimates and raw counts for a group of reports."""
    totals = _totals(outcomes)
    counts = counts_dict(totals)
    block: dict[str, Any] = {
        "n_reports": len(outcomes),
        "n_items": len(outcomes) * len(FIELDS),
        "counts": counts,
    }
    block.update(metrics_from_totals(totals))
    return block


# ---------------------------------------------------------------------------
# Per-field precision / recall / F1
# ---------------------------------------------------------------------------


def per_field_block(outcomes: Sequence[ReportOutcome]) -> dict[str, dict[str, Any]]:
    """Per-field precision, recall and F1 (defined over all reports given)."""
    result: dict[str, dict[str, Any]] = {}
    for name in FIELDS:
        tp = fp = fn = 0
        n_present = 0
        n_answers = 0
        for outcome in outcomes:
            item = outcome.items[name]
            if item.status == "present":
                n_present += 1
                if not item.correct:
                    fn += 1
            if not item.abstained:
                n_answers += 1
                if item.correct:
                    tp += 1
                else:
                    fp += 1
        precision = _div(tp, tp + fp)
        recall = _div(tp, tp + fn)
        if precision is None and recall is None:
            f1: float | None = None
        elif (precision or 0.0) + (recall or 0.0) == 0:
            f1 = 0.0
        else:
            p, r = precision or 0.0, recall or 0.0
            f1 = 2 * p * r / (p + r)
        result[name] = {
            "n_present": n_present,
            "n_answers": n_answers,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    return result


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals
# ---------------------------------------------------------------------------


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile of an already sorted, non-empty sequence."""
    if not sorted_values:
        raise ValueError("percentile of empty sequence")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * q / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    fraction = position - lower
    return float(sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * fraction)


def bootstrap_ci(
    outcomes: Sequence[ReportOutcome],
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    metrics: Sequence[str] = CI_METRICS,
) -> dict[str, dict[str, Any] | None]:
    """Percentile bootstrap 95% CIs, resampling whole reports with replacement.

    The same ``seed`` and sample size always draw the same resampled report
    indices, so every configuration evaluated with the same seed and the same
    stratum size uses the same bootstrap samples.
    """
    if not outcomes or n_resamples <= 0:
        return {name: None for name in metrics}
    rows = [counts_vector(outcome) for outcome in outcomes]
    n = len(rows)
    width = len(rows[0])
    rng = random.Random(seed)
    samples: dict[str, list[float]] = {name: [] for name in metrics}
    for _ in range(n_resamples):
        totals = [0] * width
        for _ in range(n):
            row = rows[rng.randrange(n)]
            for index in range(width):
                totals[index] += row[index]
        values = metrics_from_totals(totals)
        for name in metrics:
            value = values[name]
            if value is not None:
                samples[name].append(value)
    intervals: dict[str, dict[str, Any] | None] = {}
    for name in metrics:
        values = sorted(samples[name])
        if not values:
            intervals[name] = None
        else:
            intervals[name] = {
                "low": percentile(values, 2.5),
                "high": percentile(values, 97.5),
                "n_resamples": len(values),
            }
    return intervals


# ---------------------------------------------------------------------------
# Grouping and the full evaluation block for one system/configuration
# ---------------------------------------------------------------------------

#: Stratum codes used to derive per-stratum bootstrap seeds:
#: overall -> +3, noise level 0/1/2 -> +0/+1/+2.
_OVERALL_STRATUM_CODE = 3


def group_by_noise(outcomes: Iterable[ReportOutcome]) -> dict[int, list[ReportOutcome]]:
    groups: dict[int, list[ReportOutcome]] = {}
    for outcome in outcomes:
        groups.setdefault(outcome.noise_level, []).append(outcome)
    return dict(sorted(groups.items()))


def group_by_template(outcomes: Iterable[ReportOutcome]) -> dict[str, list[ReportOutcome]]:
    groups: dict[str, list[ReportOutcome]] = {}
    for outcome in outcomes:
        groups.setdefault(outcome.template, []).append(outcome)
    return dict(sorted(groups.items()))


def summarize(
    outcomes: Sequence[ReportOutcome],
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Everything the report needs for one system under one verifier mode."""
    overall = summary_block(outcomes)
    overall["ci"] = bootstrap_ci(
        outcomes, n_resamples=n_resamples, seed=bootstrap_seed + _OVERALL_STRATUM_CODE
    )

    by_noise: dict[str, Any] = {}
    per_field_by_noise: dict[str, Any] = {}
    for level, subset in group_by_noise(outcomes).items():
        block = summary_block(subset)
        block["ci"] = bootstrap_ci(
            subset, n_resamples=n_resamples, seed=bootstrap_seed + level
        )
        by_noise[str(level)] = block
        per_field_by_noise[str(level)] = per_field_block(subset)

    by_template: dict[str, Any] = {
        template: summary_block(subset) for template, subset in group_by_template(outcomes).items()
    }

    return {
        "overall": overall,
        "by_noise": by_noise,
        "per_field": {"overall": per_field_block(outcomes), "by_noise": per_field_by_noise},
        "by_template": by_template,
    }
