"""Prediction types shared by systems, verifier and metrics."""

from __future__ import annotations

from dataclasses import dataclass

from .catalog import FIELDS


@dataclass(frozen=True)
class Prediction:
    """One field prediction: a value plus the quote that supports it, or ABSTAIN.

    ABSTAIN is represented by ``value=None`` (and ``evidence=None``).
    """

    value: str | None = None
    evidence: str | None = None

    @property
    def abstained(self) -> bool:
        return self.value is None

    def to_dict(self) -> dict[str, str | None]:
        return {"value": self.value, "evidence": self.evidence}

    @classmethod
    def from_value_evidence(cls, value: str | None, evidence: str | None) -> "Prediction":
        if value is None:
            return ABSTAIN
        return cls(value=value, evidence=evidence)


ABSTAIN = Prediction()

#: A full prediction map: one Prediction per field in ``catalog.FIELDS``.
PredictionMap = dict[str, Prediction]


def abstain_all() -> PredictionMap:
    """A fresh prediction map in which every field abstains."""
    return {field: ABSTAIN for field in FIELDS}
