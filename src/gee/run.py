"""Command-line runner: generate data, evaluate systems, write results and report.

Usage
-----
Primary evaluation (real model served by Ollama, OpenAI-compatible endpoint)::

    set GEE_LLM_BASE_URL=http://localhost:11434/v1   (PowerShell: $env:GEE_LLM_BASE_URL = "...")
    set GEE_LLM_API_KEY=ollama
    set GEE_LLM_MODEL=<model from `ollama list`>
    python -m gee.run

Offline scripted baseline (FakeLLM, not a model result)::

    python -m gee.run --llm fake

Outputs:
    data/dataset.jsonl, data/dataset.sha256
    results/results.json
    results/REPORT.md

The real-model client is imported lazily from ``gee.llm_client`` only when
``--llm real`` is selected; the scripted FakeLLM is never used as a silent
fallback.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import importlib.metadata as _metadata
import json
import platform
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from . import __version__
from .data import (
    DEFAULT_N,
    DEFAULT_SEED,
    Report,
    dataset_to_jsonl,
    generate_dataset,
    save_dataset,
)
from .metrics import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    ReportOutcome,
    score_report,
    summarize,
)
from .report import render_report
from .systems import FakeLLM, LLMExtractor, RegexBaseline
from .verify import verify

#: Default number of reports evaluated by ``python -m gee.run``.
DEFAULT_EVAL_N = 100

SCHEMA_VERSION = 1

_SUBSET_STRATEGY = (
    "equal quota per noise level (remainder to lower levels), dataset order preserved"
)

_BOOTSTRAP_SEED_RULE = "overall: seed + 3; noise level k: seed + k"


# ---------------------------------------------------------------------------
# Subset selection
# ---------------------------------------------------------------------------


def select_subset(reports: Sequence[Report], n: int) -> list[Report]:
    """Deterministically take ``n`` reports, balanced across noise levels.

    Quotas are assigned equally across the noise levels present in the
    generated dataset (``divmod(n, n_levels)``, the remainder going to the
    lower levels); within each level reports are taken in dataset order and
    the selected reports are returned in original dataset order.  With
    ``n == len(reports)`` the whole dataset is returned.
    """
    if n < 0:
        raise ValueError("n must be non-negative")
    if n > len(reports):
        raise ValueError(f"n={n} is larger than the generated dataset ({len(reports)} reports)")
    if n == len(reports):
        return list(reports)
    levels = sorted({report.noise_level for report in reports})
    if not levels:
        return []
    base, remainder = divmod(n, len(levels))
    quotas = {level: base + (1 if index < remainder else 0) for index, level in enumerate(levels)}
    taken = {level: 0 for level in levels}
    chosen: set[str] = set()
    for report in reports:
        if taken[report.noise_level] < quotas[report.noise_level]:
            chosen.add(report.id)
            taken[report.noise_level] += 1
    return [report for report in reports if report.id in chosen]


# ---------------------------------------------------------------------------
# Environment / provenance
# ---------------------------------------------------------------------------


def _package_version(name: str) -> str:
    try:
        return _metadata.version(name)
    except _metadata.PackageNotFoundError:
        return "not installed"


def environment_info() -> dict[str, Any]:
    """Runtime versions and platform recorded in results.json."""
    packages = {"gee": __version__}
    for name in ("pytest", "setuptools", "wheel"):
        version = _package_version(name)
        if version != "not installed":
            packages[name] = version
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "packages": packages,
        "runtime_dependencies": "none (Python standard library only)",
    }


# ---------------------------------------------------------------------------
# Clients and evaluation
# ---------------------------------------------------------------------------


def build_llm_client(mode: str, cache_path: str | Path | None = None) -> Any:
    """Create the LLM client for ``mode`` ('fake' or 'real').

    The real client's responses are cached at ``cache_path`` when given (the
    runner passes ``<results-dir>/llm_cache.jsonl``).
    """
    if mode == "fake":
        return FakeLLM()
    if mode == "real":
        # Imported lazily so offline/scripted runs never touch the network
        # client module.  Missing configuration or an unreachable server raises
        # LLMClientError with a clear message; there is no fallback to FakeLLM.
        from .llm_client import client_from_env

        return client_from_env(cache_path=cache_path)
    raise ValueError(f"unknown LLM mode: {mode!r}")


def describe_model(client: Any, mode: str) -> dict[str, Any]:
    """Model provenance dictionary stored in results.json."""
    if mode == "fake":
        return {
            "kind": "scripted_baseline",
            "name": getattr(client, "model", "fake-scripted-v1"),
            "label": "scripted baseline, not a model result",
            "digest": None,
            "size_bytes": None,
            "ollama_show_available": False,
        }
    info_method = getattr(client, "model_info", None)
    info = dict(info_method()) if callable(info_method) else {}
    described: dict[str, Any] = {
        "kind": "real_model",
        "name": getattr(client, "model", info.get("name", "unknown")),
    }
    described.update(info)
    described["kind"] = "real_model"
    described.setdefault("name", getattr(client, "model", "unknown"))
    return described


def _evaluate_one(
    system: Any,
    *,
    kind: str,
    display_name: str,
    is_scripted_baseline: bool,
    reports: Sequence[Report],
    n_resamples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    """Run one system with and without the verifier and summarise both."""
    raw_outcomes: list[ReportOutcome] = []
    verified_outcomes: list[ReportOutcome] = []
    rejection_reasons: Counter[str] = Counter()

    for report in reports:
        predictions = system.extract(report.text)
        raw_outcomes.append(score_report(report, predictions))
        outcome = verify(report.text, predictions)
        for reason in outcome.rejections.values():
            rejection_reasons[reason] += 1
        verified_outcomes.append(score_report(report, outcome.predictions))

    raw = summarize(raw_outcomes, n_resamples=n_resamples, bootstrap_seed=bootstrap_seed)
    verified = summarize(verified_outcomes, n_resamples=n_resamples, bootstrap_seed=bootstrap_seed)
    raw["n_rejected"] = 0
    raw["rejections"] = {}
    verified["n_rejected"] = int(sum(rejection_reasons.values()))
    verified["rejections"] = dict(sorted(rejection_reasons.items()))

    result: dict[str, Any] = {
        "kind": kind,
        "display_name": display_name,
        "is_scripted_baseline": is_scripted_baseline,
        "raw": raw,
        "verified": verified,
    }
    if hasattr(system, "calls"):
        result["calls"] = system.calls
    if hasattr(system, "parse_errors"):
        result["parse_errors"] = system.parse_errors
    return result


def evaluate(
    reports: Sequence[Report],
    llm_mode: str,
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    cache_path: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate regex and LLM systems on ``reports``.

    Returns ``(systems_results, llm_provenance)``.
    """
    client = build_llm_client(llm_mode, cache_path=cache_path)
    model = describe_model(client, llm_mode)

    regex = RegexBaseline()
    regex_result = _evaluate_one(
        regex,
        kind="regex_baseline",
        display_name="Regex baseline",
        is_scripted_baseline=False,
        reports=reports,
        n_resamples=n_resamples,
        bootstrap_seed=bootstrap_seed,
    )

    llm_extractor = LLMExtractor(client, name="llm")
    if llm_mode == "fake":
        llm_display = "FakeLLM (scripted baseline, not a model result)"
    else:
        llm_display = f"LLM extractor ({model['name']})"
    llm_result = _evaluate_one(
        llm_extractor,
        kind="scripted_baseline" if llm_mode == "fake" else "real_llm",
        display_name=llm_display,
        is_scripted_baseline=(llm_mode == "fake"),
        reports=reports,
        n_resamples=n_resamples,
        bootstrap_seed=bootstrap_seed,
    )

    llm_info: dict[str, Any] = {
        "mode": "fake" if llm_mode == "fake" else "real",
        "model": model,
        "scripted_baseline": llm_mode == "fake",
        "calls": llm_extractor.calls,
        "parse_errors": llm_extractor.parse_errors,
    }
    cache_stats = getattr(client, "cache_stats", None)
    if isinstance(cache_stats, dict):
        llm_info["cache"] = dict(cache_stats)

    systems = {"regex": regex_result, "llm": llm_result}
    return systems, llm_info


# ---------------------------------------------------------------------------
# Output assembly and CLI
# ---------------------------------------------------------------------------


def build_results(
    *,
    all_reports: Sequence[Report],
    evaluated_reports: Sequence[Report],
    dataset_digest: str,
    systems: dict[str, Any],
    llm_info: dict[str, Any],
    arguments: dict[str, Any],
    seed: int,
    n_resamples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    evaluated_payload = dataset_to_jsonl(list(evaluated_reports)).encode("utf-8")
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "arguments": arguments,
        "dataset": {
            "generator": "gee.data.generate_dataset",
            "seed": seed,
            "size": len(all_reports),
            "evaluated": len(evaluated_reports),
            "report_ids": [report.id for report in evaluated_reports],
            "subset_strategy": _SUBSET_STRATEGY,
            "sha256": dataset_digest,
            "evaluated_sha256": hashlib.sha256(evaluated_payload).hexdigest(),
            "jsonl": "dataset.jsonl",
            "sha256_file": "dataset.sha256",
        },
        "bootstrap": {
            "resamples": n_resamples,
            "seed": bootstrap_seed,
            "unit": "report",
            "interval": "percentile 95%",
            "stratum_seed_rule": _BOOTSTRAP_SEED_RULE,
        },
        "environment": environment_info(),
        "llm": llm_info,
        "systems": systems,
    }


def run(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``python -m gee.run``; returns a process exit code."""
    parser = argparse.ArgumentParser(
        prog="python -m gee.run",
        description=(
            "Evaluate grounded structured-field extraction on synthetic lab reports. "
            "By default the LLM extractor calls a real model served by Ollama through an "
            "OpenAI-compatible endpoint (configured by GEE_LLM_BASE_URL, GEE_LLM_API_KEY and "
            "GEE_LLM_MODEL). Use --llm fake for the offline scripted baseline, which is not "
            "a model result."
        ),
    )
    parser.add_argument(
        "--llm",
        choices=("real", "fake"),
        default="real",
        help="'real' (default): real model via Ollama; 'fake': offline scripted baseline (not a model result)",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=DEFAULT_EVAL_N,
        help=f"number of reports to evaluate (subset of the generated dataset, default {DEFAULT_EVAL_N})",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"generator seed (default {DEFAULT_SEED})")
    parser.add_argument(
        "--dataset-size",
        type=int,
        default=DEFAULT_N,
        help=f"number of synthetic reports to generate before subsetting (default {DEFAULT_N})",
    )
    parser.add_argument("--data-dir", default="data", help="directory for dataset.jsonl and dataset.sha256 (default: data)")
    parser.add_argument(
        "--results-dir",
        default="results",
        help="directory for results.json and REPORT.md (default: results)",
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=DEFAULT_BOOTSTRAP_RESAMPLES,
        help=f"bootstrap resamples for 95%% CIs (default {DEFAULT_BOOTSTRAP_RESAMPLES})",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=DEFAULT_BOOTSTRAP_SEED,
        help=f"bootstrap seed (default {DEFAULT_BOOTSTRAP_SEED})",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.dataset_size < 0:
        parser.error("--dataset-size must be non-negative")
    if args.n < 1:
        parser.error("--n must be at least 1")
    if args.n > args.dataset_size:
        parser.error(f"--n ({args.n}) cannot exceed --dataset-size ({args.dataset_size})")
    if args.bootstrap_resamples < 0:
        parser.error("--bootstrap-resamples must be non-negative")

    # 1. Generate the full synthetic dataset and derive the evaluated subset.
    all_reports = generate_dataset(n=args.dataset_size, seed=args.seed)
    evaluated_reports = select_subset(all_reports, args.n)
    dataset_payload = dataset_to_jsonl(all_reports).encode("utf-8")
    dataset_digest = hashlib.sha256(dataset_payload).hexdigest()

    # 2. Evaluate in memory first: a real-model failure must not leave a
    #    half-written results/report behind.  Real-model replies are cached in
    #    <results-dir>/llm_cache.jsonl as they arrive, so a rerun is offline.
    results_dir = Path(args.results_dir)
    systems, llm_info = evaluate(
        evaluated_reports,
        args.llm,
        n_resamples=args.bootstrap_resamples,
        bootstrap_seed=args.bootstrap_seed,
        cache_path=results_dir / "llm_cache.jsonl",
    )

    results = build_results(
        all_reports=all_reports,
        evaluated_reports=evaluated_reports,
        dataset_digest=dataset_digest,
        systems=systems,
        llm_info=llm_info,
        arguments={
            "llm": args.llm,
            "n": args.n,
            "seed": args.seed,
            "dataset_size": args.dataset_size,
            "bootstrap_resamples": args.bootstrap_resamples,
            "bootstrap_seed": args.bootstrap_seed,
        },
        seed=args.seed,
        n_resamples=args.bootstrap_resamples,
        bootstrap_seed=args.bootstrap_seed,
    )

    # 3. Write dataset, results and report.
    data_dir = Path(args.data_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path, sha_path, saved_digest = save_dataset(all_reports, data_dir)
    if saved_digest != dataset_digest:  # pragma: no cover - defensive
        raise RuntimeError("dataset digest changed between hashing and saving")

    results_path = results_dir / "results.json"
    results_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report_path = results_dir / "REPORT.md"
    report_path.write_text(render_report(results), encoding="utf-8")

    # 4. Short console summary.
    label = "scripted baseline, not a model result" if args.llm == "fake" else f"real model: {llm_info['model']['name']}"
    print(f"LLM mode: {args.llm} ({label})")
    print(f"Evaluated {len(evaluated_reports)} of {len(all_reports)} reports (seed {args.seed})")
    def _fmt(value: Any) -> str:
        return "n/a" if value is None else f"{value:.3f}"

    for key in ("regex", "llm"):
        system = systems[key]
        raw, verified = system["raw"]["overall"], system["verified"]["overall"]
        print(
            f"  {key}: raw acc={_fmt(raw['accuracy'])} cov={_fmt(raw['coverage'])} "
            f"cit={_fmt(raw['citation_correctness'])} | "
            f"verified acc={_fmt(verified['accuracy'])} cov={_fmt(verified['coverage'])} "
            f"rejected={system['verified']['n_rejected']}"
        )
    print(f"Dataset: {jsonl_path} (sha256 {saved_digest})")
    print(f"Results: {results_path}")
    print(f"Report:  {report_path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: turn real-client failures into a clear message + exit code."""
    try:
        return run(argv)
    except Exception as exc:  # noqa: BLE001 - re-raised unless it is a client error
        # Check the defining module without importing gee.llm_client so that
        # --llm fake never loads the network client module.
        if type(exc).__module__ == "gee.llm_client":
            print(f"error: {exc}", file=sys.stderr)
            return 2
        raise


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
