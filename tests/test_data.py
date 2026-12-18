"""Tests for the synthetic data generator."""

from __future__ import annotations

import hashlib
import json

import pytest

from gee.catalog import AUX_FIELDS, FIELDS, FLAGS, LAB_NAMES, TEMPLATES, ANALYTES
from gee.data import (
    DEFAULT_N,
    DEFAULT_SEED,
    apply_char_noise,
    generate_dataset,
    load_dataset,
    save_dataset,
    sha256_file,
)
from gee.text import AMBIGUOUS, canonical_value, truth_status


@pytest.fixture(scope="module")
def dataset():
    return generate_dataset(n=48, seed=7)


@pytest.fixture(scope="module")
def full_dataset():
    return generate_dataset(n=DEFAULT_N, seed=DEFAULT_SEED)


def test_defaults_are_seed_42_and_300_reports(full_dataset):
    assert DEFAULT_SEED == 42
    assert DEFAULT_N == 300
    assert len(full_dataset) == 300
    assert [r.to_dict() for r in full_dataset] == [
        r.to_dict() for r in generate_dataset(n=300, seed=42)
    ]


def test_generator_is_deterministic_for_same_seed():
    a = [r.to_dict() for r in generate_dataset(n=48, seed=11)]
    b = [r.to_dict() for r in generate_dataset(n=48, seed=11)]
    assert a == b


def test_different_seed_changes_reports():
    a = [r.to_dict() for r in generate_dataset(n=48, seed=11)]
    b = [r.to_dict() for r in generate_dataset(n=48, seed=12)]
    assert a != b


def test_report_shape_and_balanced_design(dataset):
    assert [r.id for r in dataset] == [f"r{i:04d}" for i in range(48)]
    assert {r.template for r in dataset} == set(TEMPLATES)
    assert sorted({r.noise_level for r in dataset}) == [0, 1, 2]
    for level in (0, 1, 2):
        level_reports = [r for r in dataset if r.noise_level == level]
        assert len(level_reports) == 16
        # every template appears equally often within a noise level
        for template in TEMPLATES:
            assert sum(r.template == template for r in level_reports) == 4
    for r in dataset:
        assert set(r.truth) == set(FIELDS)
        assert r.text.strip()
        assert isinstance(r.meta["char_noise_events"], int)
        assert isinstance(r.meta["lines_dropped"], int)


def test_truth_values_come_from_the_lexicon(dataset):
    for r in dataset:
        for f in FIELDS:
            t = r.truth[f]
            if t is None or t == AMBIGUOUS:
                continue
            status = truth_status(t)
            assert status == "present"
            canonical = canonical_value(f, t)
            if f == "test_name":
                assert canonical in {a.name for a in ANALYTES}
            elif f == "abnormal_flag":
                assert canonical in FLAGS
            elif f == "lab_name":
                assert canonical in {lab.casefold() for lab in LAB_NAMES}


def test_missing_fields_and_conflicts_exist(full_dataset):
    nulls = sum(r.truth[f] is None for r in full_dataset for f in FIELDS)
    ambiguous = [r for r in full_dataset if r.truth["value"] == AMBIGUOUS]
    assert nulls > 0
    assert len(ambiguous) > 0
    # Only the value field is ever made ambiguous by a conflict.
    for r in full_dataset:
        for f in FIELDS:
            if f != "value":
                assert r.truth[f] != AMBIGUOUS
        # The test name is never lost; the value is only lost when the sole
        # "Value:" line of a key:value report was dropped at noise level 2.
        assert r.truth["test_name"] is not None
        if r.truth["value"] is None:
            assert r.template == "key_value"
            assert r.noise_level == 2
            assert r.meta["lines_dropped"] > 0


def test_missing_field_is_actually_absent_without_line_drops(dataset):
    checked = 0
    for r in dataset:
        intended = r.meta["intended_missing_field"]
        if intended is None or r.meta["lines_dropped"] > 0:
            continue
        assert intended in AUX_FIELDS
        assert r.truth[intended] is None
        checked += 1
    assert checked > 0


def test_conflict_marks_value_ambiguous_without_line_drops(dataset):
    checked = 0
    for r in dataset:
        if r.meta["intended_conflict_value"] and r.meta["lines_dropped"] == 0:
            assert r.truth["value"] == AMBIGUOUS
            # everything else stays unambiguous
            for f in FIELDS:
                if f != "value":
                    assert r.truth[f] != AMBIGUOUS
            checked += 1
    assert checked > 0


def _printed_values(report) -> list[str]:
    """Pull the printed result value(s) out of a clean report of any template."""
    import re

    text = report.text
    if report.template == "table":
        rows = [
            line
            for line in text.splitlines()
            if line.startswith("|") and "---" not in line and "Result" not in line
        ]
        return [row.split("|")[2].strip() for row in rows]
    if report.template == "key_value":
        return [line.split(":", 1)[1].strip() for line in text.splitlines() if line.startswith("Value: ")]
    if report.template == "narrative":
        return re.findall(r"level of ([0-9.]+)", text)
    # compact: "Test: <value> ..." lines (the footer starts with "Collected")
    return [
        line.split(": ", 1)[1].split()[0]
        for line in text.splitlines()
        if ": " in line and not line.startswith("Collected")
    ]


def test_clean_conflicting_reports_are_ambiguous(full_dataset):
    clean_conflicts = [
        r
        for r in full_dataset
        if r.noise_level == 0 and r.meta["intended_conflict_value"] and r.meta["lines_dropped"] == 0
    ]
    assert len(clean_conflicts) >= 5
    assert {r.template for r in clean_conflicts} == set(TEMPLATES)
    for r in clean_conflicts:
        assert r.truth["value"] == AMBIGUOUS
        # Both conflicting numbers are printed, and they differ.
        numbers = _printed_values(r)
        assert len(numbers) == 2 and len(set(numbers)) == 2


def test_noise_level_zero_is_clean(full_dataset):
    for r in full_dataset:
        if r.noise_level == 0:
            assert r.meta["char_noise_events"] == 0
            assert r.meta["lines_dropped"] == 0


def test_noise_level_one_only_character_noise(full_dataset):
    events = []
    for r in full_dataset:
        if r.noise_level == 1:
            assert r.meta["lines_dropped"] == 0
            assert r.meta["char_noise_events"] <= 2
            events.append(r.meta["char_noise_events"])
    assert sum(events) > 0


def test_noise_level_two_has_dropped_lines_and_char_noise(full_dataset):
    level_two = [r for r in full_dataset if r.noise_level == 2]
    assert any(r.meta["lines_dropped"] > 0 for r in level_two)
    assert any(r.meta["char_noise_events"] > 0 for r in level_two)
    assert all(r.meta["lines_dropped"] <= 2 for r in level_two)
    assert all(r.meta["char_noise_events"] <= 4 for r in level_two)


def test_dropping_a_value_line_changes_truth(full_dataset):
    """Truth is derived from surviving lines: a dropped Value line removes it."""
    examples = [
        r
        for r in full_dataset
        if r.template == "key_value"
        and r.noise_level == 2
        and r.meta["intended_conflict_value"]
        and r.truth["value"] not in (None, AMBIGUOUS)
    ]
    if examples:
        r = examples[0]
        assert r.text.count("Value:") == 1
    key_value_lost = [
        r
        for r in full_dataset
        if r.template == "key_value"
        and r.noise_level == 2
        and r.meta["intended_missing_field"] is None
        and r.truth["value"] is None
    ]
    assert key_value_lost, "expected at least one report whose only value was dropped"


def test_apply_char_noise_is_deterministic_and_seeded():
    import random

    text = "Laboratory Report\nOn 2025-03-14, a Hemoglobin level of 13.4 g/dL was recorded."
    first = apply_char_noise(text, 2, random.Random(5))
    second = apply_char_noise(text, 2, random.Random(5))
    assert first == second
    assert first[1] >= 1
    assert first[0] != text
    clean = apply_char_noise(text, 0, random.Random(5))
    assert clean == (text, 0)


def test_save_and_load_round_trip(tmp_path):
    reports = generate_dataset(n=24, seed=3)
    jsonl_path, sha_path, digest = save_dataset(reports, tmp_path)
    assert jsonl_path.name == "dataset.jsonl"
    assert sha_path.name == "dataset.sha256"

    payload = jsonl_path.read_bytes()
    assert hashlib.sha256(payload).hexdigest() == digest
    assert sha256_file(jsonl_path) == digest
    assert sha_path.read_text(encoding="utf-8").strip() == f"{digest}  dataset.jsonl"
    assert payload.endswith(b"\n") and b"\r\n" not in payload
    assert payload.decode("utf-8").count("\n") == 24

    lines = payload.decode("utf-8").splitlines()
    assert all(json.loads(line)["id"].startswith("r") for line in lines)

    loaded = load_dataset(jsonl_path)
    assert [r.to_dict() for r in loaded] == [r.to_dict() for r in reports]

    # Saving the same reports again gives a byte-identical file and hash.
    _, _, digest_again = save_dataset(reports, tmp_path)
    assert digest_again == digest


def test_save_is_stable_across_processes_and_paths(tmp_path):
    reports_a = generate_dataset(n=30, seed=42)
    reports_b = generate_dataset(n=30, seed=42)
    _, _, digest_a = save_dataset(reports_a, tmp_path / "a")
    _, _, digest_b = save_dataset(reports_b, tmp_path / "b")
    assert digest_a == digest_b


def test_generate_with_zero_reports():
    assert generate_dataset(n=0) == []


def test_negative_n_is_rejected():
    with pytest.raises(ValueError):
        generate_dataset(n=-1)
