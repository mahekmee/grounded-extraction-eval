"""Common interfaces and candidate-resolution logic for extraction systems."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from ..catalog import FIELDS
from ..text import canonical_value
from ..types import ABSTAIN, Prediction, PredictionMap


@runtime_checkable
class Extractor(Protocol):
    """Anything that turns report text into one prediction per field."""

    name: str

    def extract(self, text: str) -> PredictionMap:  # pragma: no cover - protocol
        ...


@dataclass
class CandidateSet:
    """Collects ``(value, evidence)`` candidates per field and resolves them.

    Resolution rule shared by both systems:

    * no candidate -> ABSTAIN (the field is not in the report);
    * candidates that are all equivalent after ``canonical_value`` -> answer
      with the first candidate's surface value and evidence;
    * two or more distinct canonical values -> ABSTAIN (the report conflicts).
    """

    candidates: dict[str, list[tuple[str, str]]] = field(
        default_factory=lambda: {name: [] for name in FIELDS}
    )

    def add(self, field_name: str, value: str | None, evidence: str) -> None:
        if field_name not in self.candidates:
            raise KeyError(f"unknown field {field_name!r}")
        if value is None:
            return
        value = value.strip()
        evidence = evidence.strip()
        if not value or not evidence:
            return
        self.candidates[field_name].append((value, evidence))

    def distinct_values(self, field_name: str) -> list[str]:
        """Distinct canonical values seen for ``field_name``, in first-seen order."""
        seen: list[str] = []
        for value, _ in self.candidates[field_name]:
            key = canonical_value(field_name, value)
            if key not in seen:
                seen.append(key)
        return seen

    def resolve(self) -> PredictionMap:
        resolved: PredictionMap = {}
        for name in FIELDS:
            candidates = self.candidates[name]
            if len(self.distinct_values(name)) == 1:
                value, evidence = candidates[0]
                resolved[name] = Prediction(value=value, evidence=evidence)
            else:
                resolved[name] = ABSTAIN
        return resolved
