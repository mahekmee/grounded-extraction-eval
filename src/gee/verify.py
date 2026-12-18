"""Deterministic citation verifier.

A non-abstaining prediction is accepted only if

1. its ``evidence`` is a non-empty, verbatim substring of the report text, and
2. the normalised ``value`` occurs in the normalised evidence.

Anything else is forced to ABSTAIN.  The check is deliberately literal: it
does not repair OCR errors, typos, unit spellings or test aliases, so an
answer that is semantically right but not literally quoted is rejected.  The
verifier certifies *grounding*, not *correctness*: a wrong value that is
literally printed in the quoted passage still passes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .catalog import FIELDS
from .text import normalize_surface
from .types import ABSTAIN, Prediction, PredictionMap

#: Reasons a non-abstaining prediction can be rejected.
REASON_EMPTY = "empty_value_or_evidence"
REASON_NOT_VERBATIM = "evidence_not_verbatim"
REASON_VALUE_NOT_IN_EVIDENCE = "value_not_in_evidence"


def check_prediction(text: str, prediction: Prediction) -> tuple[bool, str | None]:
    """Check one prediction against ``text``.

    Returns ``(ok, reason)``.  Abstentions are always ``ok`` with no reason.
    """
    if prediction.value is None:
        return True, None
    if prediction.evidence is None:
        return False, REASON_EMPTY
    if not prediction.value.strip() or not prediction.evidence.strip():
        return False, REASON_EMPTY
    if prediction.evidence not in text:
        return False, REASON_NOT_VERBATIM
    norm_value = normalize_surface(prediction.value)
    norm_evidence = normalize_surface(prediction.evidence)
    if not norm_value or norm_value not in norm_evidence:
        return False, REASON_VALUE_NOT_IN_EVIDENCE
    return True, None


@dataclass(frozen=True)
class VerificationOutcome:
    """Verified predictions plus the reason each rejected answer was dropped."""

    predictions: PredictionMap
    rejections: dict[str, str] = field(default_factory=dict)

    @property
    def n_rejected(self) -> int:
        return len(self.rejections)


def verify(text: str, predictions: PredictionMap) -> VerificationOutcome:
    """Verify every field; rejected or missing answers become ABSTAIN."""
    verified: PredictionMap = {}
    rejections: dict[str, str] = {}
    for name in FIELDS:
        prediction = predictions.get(name, ABSTAIN)
        if prediction.value is None:
            verified[name] = ABSTAIN
            continue
        ok, reason = check_prediction(text, prediction)
        if ok:
            verified[name] = prediction
        else:
            verified[name] = ABSTAIN
            rejections[name] = reason or "rejected"
    return VerificationOutcome(predictions=verified, rejections=rejections)


def is_grounded(text: str, prediction: Prediction) -> bool:
    """True if a non-abstaining prediction passes the verifier's checks."""
    if prediction.value is None:
        return False
    ok, _ = check_prediction(text, prediction)
    return ok
