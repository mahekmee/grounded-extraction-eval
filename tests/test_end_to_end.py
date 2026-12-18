"""End-to-end tests for the offline runner (--llm fake), report generation and subsetting."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from gee import run as run_module
from gee.catalog import FIELDS
from gee.data import dataset_to_jsonl, generate_dataset, load_dataset, sha256_file
from gee.metrics import score_report, summary_block
from gee.run import select_subset
from gee.systems import RegexBaseline
from gee.text import canonical_value

REQUIRED_LIMITATION_PHRASES = (
    "no clinical validity",
    "written by the same author",
    "may therefore be optimistic",
    "survive line dropping and character noise",
    "two different values survive",
    "written by the author",
    "may not transfer to real reports",
    "reported exactly as produced",
    "not tuned on the evaluation set",
    "scripted baseline, not a model result",
)


# ---------------------------------------------------------------------------
# Subset selection
# ---------------------------------------------------------------------------


def test_select_subset_is_stratified_by_noise_level_and_deterministic():
    reports = generate_dataset(n=90, seed=42)
    subset = select_subset(reports, 30)
    assert len(subset) == 30
    for level in (0, 1, 2):
        assert sum(r.noise_level == level for r in subset) == 10
    # dataset order is preserved
    positions = [reports.index(r) for r in subset]
    assert positions == sorted(positions)
    # deterministic
    assert [r.id for r in select_subset(reports, 30)] == [r.id for r in subset]


def test_select_subset_assigns_remainder_to_lower_noise_levels():
    reports = generate_dataset(n=30, seed=7)
    subset = select_subset(reports, 10)
    counts = {level: sum(r.noise_level == level for r in subset) for level in (0, 1, 2)}
    assert counts == {0: 4, 1: 3, 2: 3}
    assert len(subset) == 10


def test_select_subset_with_full_n_returns_everything_in_order():
    reports = generate_dataset(n=30, seed=3)
    subset = select_subset(reports, 30)
    assert [r.id for r in subset] == [r.id for r in reports]


def test_select_subset_validates_n():
    reports = generate_dataset(n=12, seed=1)
    with pytest.raises(ValueError):
        select_subset(reports, -1)
    with pytest.raises(ValueError):
        select_subset(reports, 13)


# ---------------------------------------------------------------------------
# Full offline run with --llm fake
# ---------------------------------------------------------------------------


@pytest.fixture()
def fake_run(tmp_path, monkeypatch):
    # Sanitised environment: fake mode must not need or read any GEE_* variable.
    for name in list(__import__("os").environ):
        if name.startswith("GEE_"):
            monkeypatch.delenv(name, raising=False)
    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    exit_code = run_module.run(
        [
            "--llm",
            "fake",
            "--n",
            "12",
            "--seed",
            "42",
            "--dataset-size",
            "24",
            "--bootstrap-resamples",
            "30",
            "--bootstrap-seed",
            "12345",
            "--data-dir",
            str(data_dir),
            "--results-dir",
            str(results_dir),
        ]
    )
    results_path = results_dir / "results.json"
    report_path = results_dir / "REPORT.md"
    results = json.loads(results_path.read_text(encoding="utf-8"))
    report = report_path.read_text(encoding="utf-8")
    return {
        "exit_code": exit_code,
        "tmp": tmp_path,
        "data_dir": data_dir,
        "results_dir": results_dir,
        "results": results,
        "report": report,
    }


def test_fake_run_writes_dataset_results_and_report(fake_run):
    assert fake_run["exit_code"] == 0
    data_dir = fake_run["data_dir"]
    results_dir = fake_run["results_dir"]
    assert (data_dir / "dataset.jsonl").is_file()
    assert (data_dir / "dataset.sha256").is_file()
    assert (results_dir / "results.json").is_file()
    assert (results_dir / "REPORT.md").is_file()
    payload = (data_dir / "dataset.jsonl").read_bytes()
    assert payload.endswith(b"\n")
    assert len(load_dataset(data_dir / "dataset.jsonl")) == 24
    assert (data_dir / "dataset.jsonl").read_bytes() == dataset_to_jsonl(
        generate_dataset(n=24, seed=42)
    ).encode("utf-8")


def test_fake_mode_does_not_import_the_network_client(tmp_path):
    import os
    import subprocess

    code = f"""
import sys
from gee.run import run
run(['--llm', 'fake', '--n', '2', '--dataset-size', '4', '--bootstrap-resamples', '2',
     '--data-dir', {str(tmp_path / 'data')!r}, '--results-dir', {str(tmp_path / 'results')!r}])
assert 'gee.llm_client' not in sys.modules, 'network client imported in fake mode'
"""
    env = {name: value for name, value in os.environ.items() if not name.startswith("GEE_")}
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False
    )
    assert completed.returncode == 0, completed.stderr
    assert (tmp_path / "results" / "REPORT.md").is_file()


def test_results_provenance_fields(fake_run):
    results = fake_run["results"]
    assert results["schema_version"] == 1
    assert results["arguments"]["llm"] == "fake"
    assert results["arguments"]["n"] == 12
    assert results["arguments"]["seed"] == 42
    dataset = results["dataset"]
    assert dataset["seed"] == 42
    assert dataset["size"] == 24
    assert dataset["evaluated"] == 12
    assert len(dataset["report_ids"]) == 12
    evaluated = select_subset(generate_dataset(n=24, seed=42), 12)
    assert dataset["report_ids"] == [r.id for r in evaluated]
    assert [r.noise_level for r in evaluated].count(0) == 4
    assert dataset["sha256"] == sha256_file(fake_run["data_dir"] / "dataset.jsonl")
    assert dataset["sha256"] == hashlib.sha256(
        (fake_run["data_dir"] / "dataset.jsonl").read_bytes()
    ).hexdigest()
    assert dataset["evaluated_sha256"] == hashlib.sha256(
        dataset_to_jsonl(evaluated).encode("utf-8")
    ).hexdigest()
    assert results["bootstrap"] == {
        "resamples": 30,
        "seed": 12345,
        "unit": "report",
        "interval": "percentile 95%",
        "stratum_seed_rule": "overall: seed + 3; noise level k: seed + k",
    }
    env = results["environment"]
    assert env["python"].startswith("3.")
    assert env["packages"]["gee"] == "0.1.0"
    assert env["runtime_dependencies"].startswith("none")


def test_results_label_fake_llm_as_scripted_baseline(fake_run):
    results = fake_run["results"]
    llm = results["llm"]
    assert llm["mode"] == "fake"
    assert llm["scripted_baseline"] is True
    assert llm["model"]["kind"] == "scripted_baseline"
    assert llm["model"]["name"] == "fake-scripted-v1"
    assert llm["model"]["label"] == "scripted baseline, not a model result"
    assert llm["calls"] == 12
    assert llm["parse_errors"] == 0
    system = results["systems"]["llm"]
    assert system["kind"] == "scripted_baseline"
    assert system["is_scripted_baseline"] is True
    assert "scripted baseline, not a model result" in system["display_name"]
    assert results["systems"]["regex"]["is_scripted_baseline"] is False


def test_results_have_all_systems_modes_metrics_and_strata(fake_run):
    results = fake_run["results"]
    assert set(results["systems"]) == {"regex", "llm"}
    for key, system in results["systems"].items():
        for mode in ("raw", "verified"):
            block = system[mode]
            assert set(block) >= {"overall", "by_noise", "per_field", "by_template", "n_rejected", "rejections"}
            overall = block["overall"]
            assert overall["n_reports"] == 12
            assert overall["n_items"] == 12 * len(FIELDS)
            for metric in (
                "accuracy",
                "coverage",
                "accuracy_on_covered",
                "citation_correctness",
                "abstain_precision",
                "abstain_recall",
                "abstain_recall_null",
                "abstain_recall_ambiguous",
            ):
                assert metric in overall, f"{key}.{mode}.{metric}"
                value = overall[metric]
                assert value is None or 0.0 <= value <= 1.0
            assert set(overall["ci"]) == {
                "accuracy",
                "coverage",
                "accuracy_on_covered",
                "citation_correctness",
                "abstain_precision",
                "abstain_recall",
            }
            for metric, interval in overall["ci"].items():
                point = overall[metric]
                if point is None:
                    assert interval is None
                else:
                    assert interval["low"] - 1e-12 <= point <= interval["high"] + 1e-12
                    assert interval["n_resamples"] == 30
            assert set(block["by_noise"]) == {"0", "1", "2"}
            assert sum(b["n_reports"] for b in block["by_noise"].values()) == 12
            for level_block in block["by_noise"].values():
                assert level_block["n_reports"] == 4
                assert set(level_block["ci"]) == set(overall["ci"])
            assert set(block["per_field"]["overall"]) == set(FIELDS)
            assert set(block["per_field"]["by_noise"]) == {"0", "1", "2"}
            for field, field_block in block["per_field"]["overall"].items():
                assert set(field_block) == {
                    "n_present", "n_answers", "tp", "fp", "fn", "precision", "recall", "f1",
                }
            assert set(block["by_template"]) <= {"compact", "key_value", "narrative", "table"}
            assert sum(t["n_reports"] for t in block["by_template"].values()) == 12


def test_verifier_effect_is_recorded_on_llm_and_regex(fake_run):
    results = fake_run["results"]
    regex = results["systems"]["regex"]
    # Regex evidence is always a literal line, so the verifier rejects nothing.
    assert regex["verified"]["n_rejected"] == 0
    assert regex["raw"]["overall"] == regex["verified"]["overall"]
    llm = results["systems"]["llm"]
    rejections = llm["verified"]["n_rejected"]
    assert rejections == sum(llm["verified"]["rejections"].values())
    assert set(llm["verified"]["rejections"]) <= {
        "empty_value_or_evidence",
        "evidence_not_verbatim",
        "value_not_in_evidence",
    }
    assert llm["raw"]["overall"]["counts"]["n_answered"] - rejections == (
        llm["verified"]["overall"]["counts"]["n_answered"]
    )


def test_reported_metrics_match_direct_computation(fake_run):
    results = fake_run["results"]
    evaluated = select_subset(generate_dataset(n=24, seed=42), 12)
    regex = RegexBaseline()
    outcomes = [score_report(report, regex.extract(report.text)) for report in evaluated]
    direct = summary_block(outcomes)
    overall = results["systems"]["regex"]["raw"]["overall"]
    for metric in ("accuracy", "coverage", "accuracy_on_covered", "citation_correctness", "abstain_precision", "abstain_recall"):
        assert overall[metric] == pytest.approx(direct[metric])
    assert overall["counts"] == direct["counts"]
    # The dataset file on disk is the generated dataset, and report_ids identify the subset.
    assert results["dataset"]["report_ids"] == [r.id for r in evaluated]
    loaded = {r.id: r for r in load_dataset(fake_run["data_dir"] / "dataset.jsonl")}
    assert all(rid in loaded for rid in results["dataset"]["report_ids"])


def test_report_is_generated_from_results_and_has_required_content(fake_run):
    report = fake_run["report"]
    results = fake_run["results"]
    assert "generated from `results/results.json`" in report
    # Provenance
    assert results["dataset"]["sha256"] in report
    assert results["dataset"]["evaluated_sha256"] in report
    assert "Generation seed | 42" in report
    assert "fake-scripted-v1" in report
    assert "scripted baseline, not a model result" in report
    assert report.count("FakeLLM rows are a scripted baseline, not a model result.") >= 5
    # Sections
    for heading in (
        "## 1. What was evaluated",
        "## 2. Provenance and settings",
        "## 3. Overall results",
        "## 4. Results by noise level",
        "## 5. Coverage vs accuracy",
        "## 6. Per-field metrics",
        "## 7. Results by template",
        "## 8. Effect of the verifier",
        "## 9. Limitations",
        "## 10. Reproduce",
    ):
        assert heading in report, heading
    for level in (0, 1, 2):
        assert f"### Noise level {level}" in report
        assert f"### Per-field metrics, noise level {level}" in report
    for field in FIELDS:
        assert f"| {field} |" in report
    # Point estimates from results.json appear in the report.
    for key in ("regex", "llm"):
        for mode in ("raw", "verified"):
            overall = results["systems"][key][mode]["overall"]
            assert f"{overall['accuracy']:.3f} [" in report
    # Verifier numbers
    llm = results["systems"]["llm"]
    assert str(llm["verified"]["n_rejected"]) in report
    for reason in llm["verified"]["rejections"]:
        assert reason in report


def test_report_contains_required_limitations(fake_run):
    report = fake_run["report"]
    limitations = report.split("## 9. Limitations", 1)[1].split("## 10. Reproduce", 1)[0]
    lowered = limitations.lower()
    for phrase in REQUIRED_LIMITATION_PHRASES:
        assert phrase.lower() in lowered, phrase
    # Other required statements.
    assert "synthetic" in lowered
    assert "no real patient data" in lowered
    assert "grounding, not correctness" in lowered
    assert "templates are written by the author" in lowered
    assert "heuristics and thresholds were not tuned" in lowered
    # The scripted-baseline warning must be prominent outside Limitations too.
    intro = report.split("## 1. What was evaluated", 1)[0]
    assert "Scripted baseline, not a model result." in intro
    assert "No language model was called" in intro


def test_report_does_not_claim_fake_is_a_real_model(fake_run):
    report = fake_run["report"]
    assert "Primary results." not in report
    assert "real model served by Ollama" not in report.split("## 9. Limitations", 1)[0]


def test_report_is_byte_identical_across_reruns(fake_run, tmp_path, monkeypatch):
    results_dir = tmp_path / "rerun_results"
    code = run_module.run(
        [
            "--llm", "fake",
            "--n", "12",
            "--seed", "42",
            "--dataset-size", "24",
            "--bootstrap-resamples", "30",
            "--bootstrap-seed", "12345",
            "--data-dir", str(tmp_path / "rerun_data"),
            "--results-dir", str(results_dir),
        ]
    )
    assert code == 0
    assert (results_dir / "REPORT.md").read_text(encoding="utf-8") == fake_run["report"]
    rerun = json.loads((results_dir / "results.json").read_text(encoding="utf-8"))
    first = dict(fake_run["results"])
    first.pop("generated_at")
    rerun.pop("generated_at")
    assert rerun == first
    assert (tmp_path / "rerun_data" / "dataset.jsonl").read_bytes() == (
        fake_run["data_dir"] / "dataset.jsonl"
    ).read_bytes()


def test_invalid_cli_arguments_are_rejected(tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        run_module.run(["--llm", "fake", "--n", "0", "--data-dir", str(tmp_path), "--results-dir", str(tmp_path)])
    assert excinfo.value.code == 2
    with pytest.raises(SystemExit) as excinfo:
        run_module.run(
            ["--llm", "fake", "--n", "50", "--dataset-size", "20", "--data-dir", str(tmp_path), "--results-dir", str(tmp_path)]
        )
    assert excinfo.value.code == 2
    assert not (tmp_path / "results.json").exists()


def test_report_rendering_works_for_a_real_model_shaped_result(fake_run):
    """The same renderer handles real-model provenance and drops the FakeLLM banner."""
    results = json.loads(json.dumps(fake_run["results"]))
    results["llm"] = {
        "mode": "real",
        "scripted_baseline": False,
        "calls": 12,
        "parse_errors": 1,
        "model": {
            "kind": "real_model",
            "name": "qwen2.5:3b",
            "serving_stack": "Ollama, OpenAI-compatible endpoint",
            "endpoint": "http://localhost:11434/v1",
            "digest": "357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b",
            "size_bytes": 1929912432,
            "parameter_size": "3.1B",
            "quantization_level": "Q4_K_M",
            "temperature": 0,
            "seed": 42,
            "response_format": "json",
            "ollama_show_available": True,
        },
        "cache": {"hits": 0, "misses": 12},
    }
    results["systems"]["llm"]["is_scripted_baseline"] = False
    results["systems"]["llm"]["kind"] = "real_llm"
    results["systems"]["llm"]["display_name"] = "LLM extractor (qwen2.5:3b)"
    results["arguments"]["llm"] = "real"
    from gee.report import render_report

    report = render_report(results)
    assert "Primary results." in report
    assert "qwen2.5:3b" in report
    assert "357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b" in report
    assert "1.80 GiB" in report
    assert "FakeLLM rows are a scripted baseline" not in report
    assert "scripted baseline, not a model result" not in report
    assert "This run used the offline FakeLLM" not in report
    assert "hits=0, misses=12" in report
