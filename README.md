# grounded-extraction-eval

A small, reproducible research-style evaluation of structured-field extraction
from synthetic lab-report-style text. For each of seven fields
(`test_name`, `value`, `unit`, `reference_range`, `abnormal_flag`,
`collection_date`, `lab_name`) a system must either return a value **with a
verbatim quote from the report** or abstain. The evaluation compares:

1. a literal, layout-aware **regex baseline**;
2. an **LLM extractor** prompted through a minimal client interface, run
   against a real model served by **Ollama** through its OpenAI-compatible API,
   and scored both **raw** and **with a deterministic citation verifier**.

The verifier accepts an answer only when its quoted evidence is a verbatim
substring of the report and contains the normalised value; everything else is
forced to abstain. All data is synthetic, generated from a seeded script.

## Quick start

### Install

```powershell
python -m pip install -e ".[dev]" --no-build-isolation
python -m pytest
```

### Run the offline tests

```powershell
python -m pytest
```

### Run the evaluation with Ollama (real model)

Start Ollama so that `http://localhost:11434` is reachable (the default after
installing Ollama), pull a model such as `qwen2.5:3b` (`ollama pull
qwen2.5:3b`), then set the environment variables and run:

```powershell
$env:GEE_LLM_BASE_URL = "http://localhost:11434/v1"
$env:GEE_LLM_API_KEY  = "ollama"      # any non-empty dummy key
$env:GEE_LLM_MODEL    = "qwen2.5:3b"  # a model from `ollama list`
python -m gee.run
```

On a system with `make`, the same run is `make eval`.

### Run the offline scripted baseline (not a model result)

```powershell
python -m gee.run --llm fake --data-dir data --results-dir results-fake
# or, with make: make eval-fake
```

### Run pytest

```powershell
python -m pytest
```

## Results summary (qwen2.5:3b, seed 42, verified)

| Configuration | Accuracy | Coverage | Accuracy on covered | Citation correctness | Abstain precision | Abstain recall |
| --- | --- | --- | --- | --- | --- | --- |
| Regex baseline / raw | 0.847 [0.796, 0.894] | 0.890 [0.840, 0.934] | 0.952 [0.935, 0.968] | 1.000 [1.000, 1.000] | 0.466 [0.361, 0.600] | 0.953 [0.892, 1.000] |
| Regex baseline / verifier on | 0.847 [0.796, 0.894] | 0.890 [0.840, 0.934] | 0.952 [0.935, 0.968] | 1.000 [1.000, 1.000] | 0.466 [0.361, 0.600] | 0.953 [0.892, 1.000] |
| LLM extractor (qwen2.5:3b) / raw | 0.112 [0.095, 0.130] | 0.167 [0.145, 0.190] | 0.670 [0.603, 0.740] | 0.851 [0.775, 0.919] | 0.096 [0.075, 0.118] | 0.875 [0.793, 0.948] |
| LLM extractor (qwen2.5:3b) / verifier on | 0.093 [0.075, 0.113] | 0.146 [0.123, 0.170] | 0.634 [0.556, 0.714] | 1.000 [1.000, 1.000] | 0.100 [0.078, 0.123] | 0.938 [0.875, 0.986] |

Per-field metrics (verified, qwen2.5:3b):

| Field | Precision | Recall | F1 | n_present | n_answers |
| --- | --- | --- | --- | --- | --- |
| test_name | n/a | 0.000 | 0.000 | 100 | 0 |
| value | 0.456 | 0.397 | 0.425 | 78 | 68 |
| unit | n/a | 0.000 | 0.000 | 95 | 0 |
| reference_range | 0.963 | 0.280 | 0.433 | 93 | 27 |
| abnormal_flag | n/a | 0.000 | 0.000 | 93 | 0 |
| collection_date | 1.000 | 0.023 | 0.045 | 87 | 2 |
| lab_name | n/a | 0.000 | 0.000 | 90 | 0 |

## How to read the report

`results/REPORT.md` is generated from `results/results.json` by
`gee.report.render_report`. It contains the following sections:

1. **What was evaluated** - the task, systems, the citation verifier and the
   exact metric definitions.
2. **Provenance and settings** - generator seed and size, evaluated subset and
   both dataset hashes, evaluated report IDs, bootstrap settings, Python and
   package versions, LLM mode, model name/digest/size, call counts, cache
   statistics and model properties.
3. **Overall results** - accuracy, coverage, accuracy on covered items,
   citation correctness, abstention precision and recall, with 95% bootstrap
   confidence intervals (`point [low, high]`), for each system with the
   verifier off (`raw`) and on (`verifier on`).
4. **Results by noise level** - the same table for noise levels 0 (clean),
   1 (character noise) and 2 (stronger character noise plus dropped lines).
5. **Coverage vs accuracy** - point estimates with raw counts, showing the
   trade-off between answering and abstaining.
6. **Per-field metrics** - precision, recall and F1 per field, overall and by
   noise level.
7. **Results by template** - metrics for the four report layouts.
8. **Effect of the verifier** - how many answers the verifier rejected, the
   rejection reasons (`empty_value_or_evidence`, `evidence_not_verbatim`,
   `value_not_in_evidence`) and the before/after accuracy, coverage and
   citation correctness.
9. **Limitations** - see below.
10. **Reproduce** - install, test and run commands, including the settings
    that produced the file.

Metric definitions in brief:

- **Accuracy** = correct answers / items whose truth is present (`null` and
  `ambiguous` truth are excluded from the denominator). Abstaining or
  answering wrongly on a present-truth field both count as incorrect.
- **Coverage** = non-abstained answers / present-truth fields.
- **Accuracy on covered** = correct answers / non-abstained answers on
  present-truth fields.
- **Citation correctness** = grounded non-abstained answers / all
  non-abstained answers (including answers on unanswerable fields). A wrong-but-grounded
  answer counts as grounded.
- **Abstain precision** = abstentions on unanswerable items / all abstentions;
  **abstain recall** = abstentions on unanswerable items / all unanswerable
  items. Unanswerable means truth is `null` (field absent) or `ambiguous`
  (conflicting values).
- **Per-field precision** = correct answers / all answers for that field
  (answers on `null`/`ambiguous` truth are never correct and count as false
  positives); **recall** = correct answers / present-truth items for that
  field; **F1** is their harmonic mean.
- **95% confidence intervals** are percentile bootstrap intervals resampling
  whole reports (default 1000 resamples, seed 12345; overall uses seed + 3 and
  noise level `k` uses seed + `k`).
- **n/a** means the denominator was zero (for example, no abstentions at all).

Comparisons are made after canonical matching: test aliases (for example `Hgb`
to `Hemoglobin`) and flag codes (`N`/`H`/`L`) are canonicalised for scoring,
while the verifier still requires the quoted evidence to contain the value as
written (with only light surface normalisation, no OCR repair or alias
expansion). The verifier certifies grounding, not correctness.

## Data

`src/gee/data.py` generates synthetic reports from `random.Random(seed)`
(default seed `42`, `300` reports) balanced over three noise levels and four
templates (`table`, `narrative`, `key_value`, `compact`). Each report draws one
test from a fixed catalog, a value (normal/low/high), a collection date and a
lab. About 30% of reports omit one auxiliary field, and about 20% repeat the
same test with a different value in the same abnormal class; conflicts make
`value` truth `ambiguous`. Noise level 1 applies typos and OCR-like character
swaps (`0/O`, `1/l`, `5/S`, `8/B`); noise level 2 applies stronger character
noise and may drop up to two lines. Ground truth is derived from the lines that
survive noise: absent -> `null`, one distinct value -> that value, two or more
distinct values -> `"ambiguous"`. Truth values are the clean pre-noise strings
printed in surviving lines even when character noise later corrupts their
surface form.

The full generated dataset is written to `data/dataset.jsonl` with its SHA-256
in `data/dataset.sha256`.

## Limitations

- All data is **synthetic**, produced by the seeded generator in
  `src/gee/data.py`. It contains no real patient data and has **no clinical
  validity**.
- The report **templates are written by the author** of this evaluation; they
  are not sampled from real laboratory reports, so results **may not transfer
  to real reports**.
- The data generator, the regex baseline and the scripted baseline (FakeLLM)
  were all **written by the same author**. Scores on these systems **may
  therefore be optimistic** relative to independently built systems or real
  reports.
- **Ground truth is derived from the lines that survive line dropping and
  character noise**: a field whose line was dropped has `null` truth, and the
  value becomes `ambiguous` when two different values survive. Numeric/date
  fields are compared against the clean pre-noise value printed in the
  surviving line, even when the noisy surface form is corrupted (OCR-style
  swaps and typos are applied after truth is fixed, and the systems see only
  the noisy surface form).
- Truth is a closed-lexicon, template-based construction; the seven fields,
  labels, analytes and units are fixed by the author's catalog, not discovered
  from real text.
- The verifier certifies **grounding, not correctness**: a wrong value that is
  literally printed inside its quoted evidence passes. It also does not
  repair OCR errors, typos or test aliases, so a semantically right answer
  that is not literally quoted is rejected.
- Results are **reported exactly as produced** by the code at the recorded
  settings. Heuristics and thresholds were **not tuned on the evaluation set**
  to improve numbers.
- Only `100` of the `300` generated reports were evaluated; the evaluated
  subset is stratified by noise level. Bootstrap intervals resample the
  evaluated reports and describe sampling variability under this synthetic
  generator, not uncertainty about real-world performance.
- The primary results come from a single real model served by Ollama with
  temperature 0 and a fixed seed. One model on one synthetic dataset is not a
  benchmark of model quality.
- FakeLLM numbers are labelled **scripted baseline, not a model result** and
  must not be read as model results.

## 10. Reproduce

```powershell
python -m pip install -e ".[dev]" --no-build-isolation
python -m pytest
# scripted baseline (offline; NOT a model result):
python -m gee.run --llm fake --n 100 --seed 42
# primary real-model run via Ollama (uses the response cache when present):
$env:GEE_LLM_BASE_URL = "http://localhost:11434/v1"
$env:GEE_LLM_API_KEY = "ollama"   # any non-empty dummy key
$env:GEE_LLM_MODEL = "<model from `ollama list`>"
python -m gee.run
```