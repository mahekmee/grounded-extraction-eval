"""Render the Markdown evaluation report from the results dictionary.

The report is a pure function of ``results/results.json``: every number shown
here is read from that structure, so the JSON file and ``REPORT.md`` can never
disagree.  Edit the code, never the generated report, when the presentation
needs to change.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

#: Main metric columns shared by the overall and per-noise tables.
_MAIN_METRICS: tuple[tuple[str, str], ...] = (
    ("accuracy", "Accuracy"),
    ("coverage", "Coverage"),
    ("accuracy_on_covered", "Accuracy on covered"),
    ("citation_correctness", "Citation correctness"),
    ("abstain_precision", "Abstain precision"),
    ("abstain_recall", "Abstain recall"),
)

_NOISE_DESCRIPTIONS: dict[int, str] = {
    0: "clean (no character noise, no dropped lines)",
    1: "moderate (character noise: typos and OCR-like swaps)",
    2: "hard (stronger character noise plus randomly dropped lines)",
}


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def _overall(block: dict[str, Any]) -> dict[str, Any]:
    """Overall summary block for one system/verifier configuration."""
    overall = block.get("overall")
    return overall if isinstance(overall, dict) else block


def _fmt_ci(block: dict[str, Any], metric: str) -> str:
    value = block.get(metric)
    if value is None:
        return "n/a"
    ci = (block.get("ci") or {}).get(metric)
    if not ci:
        return f"{value:.3f}"
    return f"{value:.3f} [{ci['low']:.3f}, {ci['high']:.3f}]"


def _cell(value: Any) -> str:
    text = "n/a" if value is None else str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def _table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    lines = ["| " + " | ".join(_cell(h) for h in headers) + " |"]
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        lines.append("| " + " | ".join(_cell(c) for c in row) + " |")
    return lines


def _configurations(results: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """``(row_label, summary_block)`` for each system and verifier mode."""
    rows: list[tuple[str, dict[str, Any]]] = []
    for key in ("regex", "llm"):
        system = results.get("systems", {}).get(key)
        if not system:
            continue
        name = system["display_name"]
        rows.append((f"{name} / raw", system["raw"]))
        rows.append((f"{name} / verifier on", system["verified"]))
    return rows


def _scripted_systems(results: dict[str, Any]) -> bool:
    return any(
        system.get("is_scripted_baseline")
        for system in results.get("systems", {}).values()
    )


def _scripted_note(results: dict[str, Any]) -> list[str]:
    if not _scripted_systems(results):
        return []
    return ["", "*FakeLLM rows are a scripted baseline, not a model result.*"]


def _model_value(model: dict[str, Any], key: str) -> Any:
    value = model.get(key)
    return "n/a" if value is None else value


def _size_human(size_bytes: Any) -> str:
    if not isinstance(size_bytes, (int, float)) or size_bytes <= 0:
        return "n/a"
    value = float(size_bytes)
    for unit in ("bytes", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            if unit == "bytes":
                return f"{int(value)} bytes"
            return f"{value:.2f} {unit} ({int(size_bytes)} bytes)"
        value /= 1024
    return str(size_bytes)


def _provenance_lines(results: dict[str, Any]) -> list[str]:
    dataset = results["dataset"]
    env = results["environment"]
    bootstrap = results["bootstrap"]
    llm = results["llm"]
    model = llm["model"]
    packages = env.get("packages", {})

    report_ids = dataset.get("report_ids", [])
    if report_ids:
        ids_text = (
            f"{len(report_ids)} reports: {report_ids[0]} to {report_ids[-1]}"
            if len(report_ids) > 1
            else report_ids[0]
        )
    else:
        ids_text = "n/a"

    rows: list[tuple[str, str]] = [
        ("Dataset generator", f"gee.data.generate_dataset(seed={dataset['seed']})"),
        ("Generation seed", str(dataset["seed"])),
        ("Dataset size (generated)", str(dataset["size"])),
        ("Reports evaluated", str(dataset["evaluated"])),
        ("Evaluated subset", dataset.get("subset_strategy", "n/a")),
        ("Evaluated report IDs", ids_text),
        ("Dataset SHA-256 (`dataset.jsonl`)", f"`{dataset['sha256']}`"),
        ("Evaluated subset SHA-256", f"`{dataset['evaluated_sha256']}`"),
        (
            "Bootstrap CIs",
            f"{bootstrap['resamples']} resamples of whole reports, percentile 95% intervals, "
            f"seed {bootstrap['seed']} ({bootstrap.get('stratum_seed_rule', '')})",
        ),
        ("Python", f"{env.get('python', 'n/a')} ({env.get('implementation', 'n/a')}); {env.get('platform', 'n/a')}"),
        (
            "Package versions",
            ", ".join(f"{name} {version}" for name, version in packages.items()),
        ),
        ("Runtime dependencies", env.get("runtime_dependencies", "none")),
        ("LLM mode", "real model served by Ollama (OpenAI-compatible API)" if llm["mode"] == "real" else "offline FakeLLM (scripted baseline, not a model result)"),
        ("Model name", str(_model_value(model, "name"))),
        ("Model kind", str(_model_value(model, "kind"))),
        ("LLM calls / parse errors", f"{llm.get('calls', 'n/a')} / {llm.get('parse_errors', 'n/a')}"),
    ]
    if llm.get("cache"):
        cache = llm["cache"]
        rows.append(
            (
                "LLM response cache",
                ", ".join(f"{key}={value}" for key, value in cache.items()),
            )
        )
    return _table(["Item", "Value"], rows)


def _model_lines(results: dict[str, Any]) -> list[str]:
    llm = results["llm"]
    model = llm["model"]
    if llm.get("scripted_baseline"):
        rows = [
            ("Name", str(model.get("name", "n/a"))),
            ("Kind", "scripted baseline"),
            ("Label", "scripted baseline, not a model result"),
            ("Notes", "Deterministic rule-based stand-in; no language model was called."),
        ]
        return _table(["Model property", "Value"], rows)

    rows: list[tuple[str, Any]] = [
        ("Name", _model_value(model, "name")),
        ("Serving stack", model.get("serving_stack", "Ollama, OpenAI-compatible endpoint")),
        ("Endpoint", _model_value(model, "endpoint")),
        ("Model digest", _model_value(model, "digest")),
        ("Model size", _size_human(model.get("size_bytes"))),
        ("Parameter size", _model_value(model, "parameter_size")),
        ("Quantization", _model_value(model, "quantization_level")),
        ("Temperature", _model_value(model, "temperature")),
        ("Seed", _model_value(model, "seed")),
        ("Response format", _model_value(model, "response_format")),
    ]
    if model.get("digest") is None and model.get("size_bytes") is None:
        rows.append(
            ("Digest/size metadata", "not available from `ollama show` or Ollama `/api/tags`")
        )
    return _table(["Model property", "Value"], rows)


def _overall_lines(results: dict[str, Any]) -> list[str]:
    headers = ["Configuration"] + [label for _, label in _MAIN_METRICS]
    rows = [
        [label] + [_fmt_ci(_overall(block), metric) for metric, _ in _MAIN_METRICS]
        for label, block in _configurations(results)
    ]
    lines = _table(headers, rows)
    lines += _scripted_note(results)
    return lines


def _by_noise_lines(results: dict[str, Any]) -> list[str]:
    first = results["systems"]["regex"]["raw"]
    levels = sorted(int(level) for level in first["by_noise"])
    headers = ["Configuration"] + [label for _, label in _MAIN_METRICS]
    lines: list[str] = []
    for level in levels:
        description = _NOISE_DESCRIPTIONS.get(level, "noise level")
        lines.append(f"### Noise level {level} - {description}")
        lines.append("")
        configs = _configurations(results)
        n_reports = configs[0][1]["by_noise"][str(level)]["n_reports"] if configs else 0
        lines.append(f"Reports evaluated: **{n_reports}**.")
        lines.append("")
        rows = []
        for label, block in configs:
            noise_block = block["by_noise"][str(level)]
            rows.append([label] + [_fmt_ci(noise_block, metric) for metric, _ in _MAIN_METRICS])
        lines += _table(headers, rows)
        lines += _scripted_note(results)
        lines.append("")
    return lines


def _coverage_lines(results: dict[str, Any]) -> list[str]:
    headers = [
        "Configuration",
        "Coverage",
        "Accuracy (all present items)",
        "Accuracy on covered",
        "Citation correctness",
        "Present items",
        "Correct",
        "Answered on present",
        "Grounded answers",
        "Unanswerable items",
        "Abstained on unanswerable",
    ]
    rows = []
    for label, block in _configurations(results):
        overall = _overall(block)
        counts = overall["counts"]
        present = counts["n_present"]
        unanswerable = counts["n_null"] + counts["n_ambiguous"]
        abstained_unanswerable = counts["n_abstained_null"] + counts["n_abstained_ambiguous"]
        rows.append(
            [
                label,
                _fmt(overall["coverage"]),
                _fmt(overall["accuracy"]),
                _fmt(overall["accuracy_on_covered"]),
                _fmt(overall["citation_correctness"]),
                present,
                counts["n_correct"],
                counts["n_covered_present"],
                counts["n_grounded_answers"],
                unanswerable,
                abstained_unanswerable,
            ]
        )
    lines = _table(headers, rows)
    lines += _scripted_note(results)
    return lines


def _per_field_rows_for(configs: list[tuple[str, dict[str, Any]]], get_block) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for label, block in configs:
        per_field = get_block(block)
        for field_name, field in per_field.items():
            rows.append(
                [
                    label,
                    field_name,
                    _fmt(field["precision"]),
                    _fmt(field["recall"]),
                    _fmt(field["f1"]),
                    field["n_present"],
                    field["n_answers"],
                ]
            )
    return rows


def _per_field_lines(results: dict[str, Any]) -> list[str]:
    configs = _configurations(results)
    headers = ["Configuration", "Field", "Precision", "Recall", "F1", "n_present", "n_answers"]

    lines = ["### Per-field metrics, all evaluated reports", ""]
    rows = _per_field_rows_for(configs, lambda block: block["per_field"]["overall"])
    lines += _table(headers, rows)
    lines += _scripted_note(results)
    lines.append("")

    first = results["systems"]["regex"]["raw"]
    levels = sorted(int(level) for level in first["per_field"]["by_noise"])
    for level in levels:
        lines.append(f"### Per-field metrics, noise level {level}")
        lines.append("")
        rows = _per_field_rows_for(
            configs, lambda block, lvl=level: block["per_field"]["by_noise"][str(lvl)]
        )
        lines += _table(headers, rows)
        lines += _scripted_note(results)
        lines.append("")
    return lines


def _template_lines(results: dict[str, Any]) -> list[str]:
    headers = [
        "Configuration",
        "Template",
        "Reports",
        "Accuracy",
        "Coverage",
        "Accuracy on covered",
        "Citation correctness",
    ]
    rows: list[list[Any]] = []
    for label, block in _configurations(results):
        for template, template_block in block["by_template"].items():
            rows.append(
                [
                    label,
                    template,
                    template_block["n_reports"],
                    _fmt(template_block["accuracy"]),
                    _fmt(template_block["coverage"]),
                    _fmt(template_block["accuracy_on_covered"]),
                    _fmt(template_block["citation_correctness"]),
                ]
            )
    lines = _table(headers, rows)
    lines += _scripted_note(results)
    return lines


def _signed_delta(before: float | None, after: float | None) -> str:
    if before is None or after is None:
        return "n/a"
    return f"{after - before:+.3f}"


def _transition(before: float | None, after: float | None) -> str:
    if before is None or after is None:
        return "n/a"
    return f"{before:.3f} -> {after:.3f} ({_signed_delta(before, after)})"


def _verifier_lines(results: dict[str, Any]) -> list[str]:
    headers = [
        "System",
        "Raw answers",
        "Verified answers",
        "Rejected answers",
        "Rejection reasons",
        "Accuracy (raw -> verified)",
        "Coverage (raw -> verified)",
        "Citation correctness (raw -> verified)",
    ]
    rows: list[list[Any]] = []
    for key in ("regex", "llm"):
        system = results.get("systems", {}).get(key)
        if not system:
            continue
        raw, verified = _overall(system["raw"]), _overall(system["verified"])
        reasons = system["verified"].get("rejections") or {}
        if reasons:
            reasons_text = ", ".join(f"{name}: {count}" for name, count in reasons.items())
        else:
            reasons_text = "none"
        rows.append(
            [
                system["display_name"],
                raw["counts"]["n_answered"],
                verified["counts"]["n_answered"],
                system["verified"].get("n_rejected", 0),
                reasons_text,
                _transition(raw["accuracy"], verified["accuracy"]),
                _transition(raw["coverage"], verified["coverage"]),
                _transition(raw["citation_correctness"], verified["citation_correctness"]),
            ]
        )
    lines = _table(headers, rows)
    lines += _scripted_note(results)
    return lines


def _limitations_lines(results: dict[str, Any]) -> list[str]:
    dataset = results["dataset"]
    llm = results["llm"]
    bullets = [
        "All data is synthetic, produced by the seeded generator in `src/gee/data.py`. "
        "It contains no real patient data and has **no clinical validity**.",
        "The report templates are written by the author of this evaluation; they are not "
        "sampled from real laboratory reports, so results may not transfer to real reports.",
        "The data generator, the regex baseline and the scripted baseline (FakeLLM) were all "
        "written by the same author. Scores on these systems may therefore be optimistic "
        "relative to independently built systems or real reports.",
        "Ground truth is derived from the lines that survive line dropping and character noise: "
        "a field whose line was dropped has `null` truth, and the value becomes `ambiguous` when "
        "two different values survive. Numeric/date fields are compared against the clean "
        "pre-noise value printed in the surviving line, even when the noisy surface form is "
        "corrupted (OCR-style swaps and typos are applied after truth is fixed, and the "
        "systems see only the noisy surface form).",
        "Truth is a closed-lexicon, template-based construction; the seven fields, labels, "
        "analytes and units are fixed by the author's catalog, not discovered from real text.",
        "The verifier certifies **grounding, not correctness**: a wrong value that is literally "
        "printed inside its quoted evidence passes. It also does not repair OCR errors, typos "
        "or test aliases, so a semantically right answer that is not literally quoted is rejected.",
        "Results are reported exactly as produced by the code at the recorded settings. "
        "Heuristics and thresholds were not tuned on the evaluation set to improve numbers.",
        "Only "
        + str(dataset["evaluated"])
        + " of the "
        + str(dataset["size"])
        + " generated reports were evaluated; the evaluated subset is stratified by noise level. "
        "Bootstrap intervals resample the evaluated reports and describe sampling variability "
        "under this synthetic generator, not uncertainty about real-world performance.",
    ]
    if llm.get("scripted_baseline"):
        bullets.append(
            "This run used the offline FakeLLM, a scripted rule-based baseline, not a language "
            "model. Its numbers are labelled **scripted baseline, not a model result** and must "
            "not be read as model results."
        )
    else:
        bullets.append(
            "The primary results come from a single real model served by Ollama with temperature 0 "
            "and a fixed seed. One model on one synthetic dataset is not a benchmark of model quality."
        )
    return [f"- {bullet}" for bullet in bullets]


def _reproduce_lines(results: dict[str, Any]) -> list[str]:
    arguments = results.get("arguments", {})
    llm = results["llm"]
    mode = llm.get("mode", arguments.get("llm", "real"))
    command = "python -m gee.run"
    if mode == "fake":
        command += " --llm fake"
    if arguments:
        parts = [command]
        for key in ("n", "seed", "dataset_size", "bootstrap_resamples", "bootstrap_seed"):
            if key in arguments:
                parts.append(f"--{key.replace('_', '-')} {arguments[key]}")
        command = " ".join(parts)
    lines = [
        "```powershell",
        "python -m pip install -e \".[dev]\" --no-build-isolation",
        "python -m pytest",
        "# scripted baseline (offline; NOT a model result):",
        "python -m gee.run --llm fake --n 100 --seed 42",
        "# primary real-model run via Ollama (uses the response cache when present):",
        "$env:GEE_LLM_BASE_URL = \"http://localhost:11434/v1\"",
        "$env:GEE_LLM_API_KEY = \"ollama\"   # any non-empty dummy key",
        "$env:GEE_LLM_MODEL = \"<model from `ollama list`>\"",
        "python -m gee.run",
        "```",
        "",
        "This report was generated with:",
        "",
        "```",
        command,
        "```",
    ]
    return lines


def render_report(results: dict[str, Any]) -> str:
    """Render the full Markdown report from a results dictionary."""
    llm = results["llm"]
    model = llm["model"]
    scripted = bool(llm.get("scripted_baseline"))

    lines: list[str] = []
    lines.append("# Grounded structured-field extraction from synthetic lab reports")
    lines.append("")
    lines.append(
        "*This file is generated from `results/results.json` by `gee.report.render_report`; "
        "do not edit it by hand.*"
    )
    lines.append("")
    if scripted:
        lines.append(
            "> **Scripted baseline, not a model result.** This run used the offline FakeLLM, a "
            "deterministic rule-based stand-in. No language model was called, and none of the "
            "numbers below are model results."
        )
    else:
        lines.append(
            "> **Primary results.** This run used a real model served by Ollama through its "
            f"OpenAI-compatible endpoint (`{model.get('name', 'unknown')}`, temperature 0, fixed seed, "
            "JSON output). Every response is cached in `results/llm_cache.jsonl`."
        )
    lines.append("")

    # ------------------------------------------------------------------ setup
    lines += ["## 1. What was evaluated", ""]
    lines.append(
        "Each report is synthetic laboratory-report-style text; systems must extract seven "
        "fields (`test_name`, `value`, `unit`, `reference_range`, `abnormal_flag`, "
        "`collection_date`, `lab_name`) and quote verbatim evidence for every value. A field that "
        "is absent or has conflicting values in the report has unanswerable truth and the correct "
        "behaviour is to abstain. Every system is scored twice: once on its raw predictions and "
        "once with the deterministic citation verifier applied."
    )
    lines.append("")
    lines.append("### Systems and configurations")
    lines.append("")
    for key in ("regex", "llm"):
        system = results["systems"].get(key)
        if not system:
            continue
        if system["is_scripted_baseline"]:
            description = (
                "prompted through the LLM client interface with the offline scripted FakeLLM "
                "(rule-based parsing with OCR repair and one-edit fuzzy matching). "
                "**Scripted baseline, not a model result.**"
            )
        elif key == "llm":
            description = (
                f"prompted through the LLM client interface to `{model.get('name', 'unknown')}` "
                "served by Ollama; a strict JSON reply parser turns the reply into predictions."
            )
        else:
            description = (
                "literal, layout-aware regular expressions over the four synthetic templates, "
                "with no OCR repair and no fuzzy matching."
            )
        lines.append(f"- **{system['display_name']}** (`{key}`): {description}")
    lines.append("")
    lines.append("### Deterministic citation verifier")
    lines.append("")
    lines.append(
        "A non-abstaining prediction is accepted only if its evidence is a non-empty, verbatim "
        "substring of the report text **and** the predicted value, after light surface "
        "normalisation (Unicode NFKC, case folding, dash unification, whitespace collapsing), "
        "occurs in the normalised evidence. Anything else is forced to `ABSTAIN`; the verifier "
        "does not repair OCR errors, typos, unit spellings or test aliases. It certifies "
        "grounding, not correctness."
    )
    lines.append("")
    lines.append("### Metric definitions")
    lines.append("")
    lines += [
        "- **Accuracy**: correct answers divided by fields with present truth. Fields whose truth "
        "is `null` or `ambiguous` are excluded from the denominator; abstaining or answering "
        "wrongly on a present-truth field both count as incorrect.",
        "- **Coverage**: non-abstained answers on present-truth fields divided by present-truth fields.",
        "- **Accuracy on covered**: correct answers divided by non-abstained answers on present-truth fields.",
        "- **Citation correctness**: grounded non-abstained answers divided by all non-abstained "
        "answers (including answers on unanswerable fields). A wrong-but-grounded answer counts as grounded.",
        "- **Abstain precision**: abstentions on unanswerable fields divided by all abstentions.",
        "- **Abstain recall**: abstentions on unanswerable fields divided by all unanswerable fields "
        "(truth is `null` or `ambiguous`).",
        "- **Per-field precision / recall / F1**: precision = correct answers divided by all answers "
        "for that field (answers on `null`/`ambiguous` truth are never correct and count as false "
        "positives); recall = correct answers divided by present-truth items for that field; F1 is "
        "their harmonic mean.",
        "- **95% confidence intervals**: percentile bootstrap over whole reports "
        f"({results['bootstrap']['resamples']} resamples, seed {results['bootstrap']['seed']}); "
        "each stratum uses a deterministic derived seed. Intervals are shown as `point [low, high]`.",
    ]
    lines.append("")

    # ------------------------------------------------------------- provenance
    lines += ["## 2. Provenance and settings", ""]
    lines += _provenance_lines(results)
    lines.append("")
    lines.append("### Model")
    lines.append("")
    lines += _model_lines(results)
    lines.append("")

    # ------------------------------------------------------------------ overall
    lines += ["## 3. Overall results", ""]
    lines += _overall_lines(results)
    lines.append("")

    # ------------------------------------------------------------------ by noise
    lines += ["## 4. Results by noise level", ""]
    lines += _by_noise_lines(results)

    # ------------------------------------------------------- coverage vs accuracy
    lines += ["## 5. Coverage vs accuracy", ""]
    lines += _coverage_lines(results)
    lines.append("")
    lines.append(
        "A system can raise accuracy by abstaining on hard items (lower coverage) or can raise "
        "coverage by committing to answers (risk of lower accuracy on covered items). "
        "`Accuracy` counts abstentions on present-truth fields as incorrect, so it reflects the "
        "combined effect; `Accuracy on covered` measures how often committed answers are right."
    )
    lines.append("")

    # --------------------------------------------------------------- per-field
    lines += ["## 6. Per-field metrics", ""]
    lines += _per_field_lines(results)

    # ---------------------------------------------------------------- template
    lines += ["## 7. Results by template", ""]
    lines += _template_lines(results)
    lines.append("")

    # ---------------------------------------------------------------- verifier
    lines += ["## 8. Effect of the verifier", ""]
    lines += _verifier_lines(results)
    lines.append("")

    # ------------------------------------------------------------- limitations
    lines += ["## 9. Limitations", ""]
    lines += _limitations_lines(results)
    lines.append("")

    # --------------------------------------------------------------- reproduce
    lines += ["## 10. Reproduce", ""]
    lines += _reproduce_lines(results)
    lines.append("")
    return "\n".join(lines)
