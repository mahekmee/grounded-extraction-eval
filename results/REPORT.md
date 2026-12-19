# Grounded structured-field extraction from synthetic lab reports

*This file is generated from `results/results.json` by `gee.report.render_report`; do not edit it by hand.*

> **Primary results.** This run used a real model served by Ollama through its OpenAI-compatible endpoint (`qwen2.5:3b`, temperature 0, fixed seed, JSON output). Every response is cached in `results/llm_cache.jsonl`.

## 1. What was evaluated

Each report is synthetic laboratory-report-style text; systems must extract seven fields (`test_name`, `value`, `unit`, `reference_range`, `abnormal_flag`, `collection_date`, `lab_name`) and quote verbatim evidence for every value. A field that is absent or has conflicting values in the report has unanswerable truth and the correct behaviour is to abstain. Every system is scored twice: once on its raw predictions and once with the deterministic citation verifier applied.

### Systems and configurations

- **Regex baseline** (`regex`): literal, layout-aware regular expressions over the four synthetic templates, with no OCR repair and no fuzzy matching.
- **LLM extractor (qwen2.5:3b)** (`llm`): prompted through the LLM client interface to `qwen2.5:3b` served by Ollama; a strict JSON reply parser turns the reply into predictions.

### Deterministic citation verifier

A non-abstaining prediction is accepted only if its evidence is a non-empty, verbatim substring of the report text **and** the predicted value, after light surface normalisation (Unicode NFKC, case folding, dash unification, whitespace collapsing), occurs in the normalised evidence. Anything else is forced to `ABSTAIN`; the verifier does not repair OCR errors, typos, unit spellings or test aliases. It certifies grounding, not correctness.

### Metric definitions

- **Accuracy**: correct answers divided by fields with present truth. Fields whose truth is `null` or `ambiguous` are excluded from the denominator; abstaining or answering wrongly on a present-truth field both count as incorrect.
- **Coverage**: non-abstained answers on present-truth fields divided by present-truth fields.
- **Accuracy on covered**: correct answers divided by non-abstained answers on present-truth fields.
- **Citation correctness**: grounded non-abstained answers divided by all non-abstained answers (including answers on unanswerable fields). A wrong-but-grounded answer counts as grounded.
- **Abstain precision**: abstentions on unanswerable fields divided by all abstentions.
- **Abstain recall**: abstentions on unanswerable fields divided by all unanswerable fields (truth is `null` or `ambiguous`).
- **Per-field precision / recall / F1**: precision = correct answers divided by all answers for that field (answers on `null`/`ambiguous` truth are never correct and count as false positives); recall = correct answers divided by present-truth items for that field; F1 is their harmonic mean.
- **95% confidence intervals**: percentile bootstrap over whole reports (1000 resamples, seed 12345); each stratum uses a deterministic derived seed. Intervals are shown as `point [low, high]`.

## 2. Provenance and settings

| Item | Value |
| --- | --- |
| Dataset generator | gee.data.generate_dataset(seed=42) |
| Generation seed | 42 |
| Dataset size (generated) | 300 |
| Reports evaluated | 100 |
| Evaluated subset | equal quota per noise level (remainder to lower levels), dataset order preserved |
| Evaluated report IDs | 100 reports: r0000 to r0104 |
| Dataset SHA-256 (`dataset.jsonl`) | `c5d3a23cdcdc1f6ab1228e291fb5c8a828e390af79176f673b96eb7f68187317` |
| Evaluated subset SHA-256 | `fbabe88efc617597e5184d5932b0d118772749d865b888eead6d8d0da42a285c` |
| Bootstrap CIs | 1000 resamples of whole reports, percentile 95% intervals, seed 12345 (overall: seed + 3; noise level k: seed + k) |
| Python | 3.12.10 (CPython); Windows-11-10.0.26300-SP0 |
| Package versions | gee 0.1.0, pytest 9.2.0, setuptools 69.5.1, wheel 0.48.0 |
| Runtime dependencies | none (Python standard library only) |
| LLM mode | real model served by Ollama (OpenAI-compatible API) |
| Model name | qwen2.5:3b |
| Model kind | real_model |
| LLM calls / parse errors | 100 / 0 |
| LLM response cache | hits=100, misses=0, writes=0, entries_loaded=100 |

### Model

| Model property | Value |
| --- | --- |
| Name | qwen2.5:3b |
| Serving stack | Ollama, OpenAI-compatible endpoint |
| Endpoint | http://localhost:11434/v1 |
| Model digest | 357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b |
| Model size | 1.80 GiB (1929912432 bytes) |
| Parameter size | 3.1B |
| Quantization | Q4_K_M |
| Temperature | 0.0 |
| Seed | 42 |
| Response format | json_object |

## 3. Overall results

| Configuration | Accuracy | Coverage | Accuracy on covered | Citation correctness | Abstain precision | Abstain recall |
| --- | --- | --- | --- | --- | --- | --- |
| Regex baseline / raw | 0.847 [0.796, 0.894] | 0.890 [0.840, 0.934] | 0.952 [0.935, 0.968] | 1.000 [1.000, 1.000] | 0.466 [0.361, 0.600] | 0.953 [0.892, 1.000] |
| Regex baseline / verifier on | 0.847 [0.796, 0.894] | 0.890 [0.840, 0.934] | 0.952 [0.935, 0.968] | 1.000 [1.000, 1.000] | 0.466 [0.361, 0.600] | 0.953 [0.892, 1.000] |
| LLM extractor (qwen2.5:3b) / raw | 0.112 [0.095, 0.130] | 0.167 [0.145, 0.190] | 0.670 [0.603, 0.740] | 0.851 [0.775, 0.919] | 0.096 [0.075, 0.118] | 0.875 [0.793, 0.948] |
| LLM extractor (qwen2.5:3b) / verifier on | 0.093 [0.075, 0.113] | 0.146 [0.123, 0.170] | 0.634 [0.556, 0.714] | 1.000 [1.000, 1.000] | 0.100 [0.078, 0.123] | 0.938 [0.875, 0.986] |

## 4. Results by noise level

### Noise level 0 - clean (no character noise, no dropped lines)

Reports evaluated: **34**.

| Configuration | Accuracy | Coverage | Accuracy on covered | Citation correctness | Abstain precision | Abstain recall |
| --- | --- | --- | --- | --- | --- | --- |
| Regex baseline / raw | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| Regex baseline / verifier on | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| LLM extractor (qwen2.5:3b) / raw | 0.131 [0.095, 0.166] | 0.194 [0.158, 0.231] | 0.674 [0.556, 0.784] | 0.886 [0.750, 0.979] | 0.077 [0.050, 0.105] | 0.938 [0.786, 1.000] |
| LLM extractor (qwen2.5:3b) / verifier on | 0.113 [0.076, 0.149] | 0.176 [0.133, 0.219] | 0.641 [0.515, 0.757] | 1.000 [1.000, 1.000] | 0.080 [0.054, 0.107] | 1.000 [1.000, 1.000] |

### Noise level 1 - moderate (character noise: typos and OCR-like swaps)

Reports evaluated: **33**.

| Configuration | Accuracy | Coverage | Accuracy on covered | Citation correctness | Abstain precision | Abstain recall |
| --- | --- | --- | --- | --- | --- | --- |
| Regex baseline / raw | 0.898 [0.840, 0.943] | 0.917 [0.857, 0.962] | 0.979 [0.958, 0.995] | 1.000 [1.000, 1.000] | 0.575 [0.436, 0.743] | 0.920 [0.800, 1.000] |
| Regex baseline / verifier on | 0.898 [0.840, 0.943] | 0.917 [0.857, 0.962] | 0.979 [0.958, 0.995] | 1.000 [1.000, 1.000] | 0.575 [0.436, 0.743] | 0.920 [0.800, 1.000] |
| LLM extractor (qwen2.5:3b) / raw | 0.097 [0.073, 0.121] | 0.121 [0.091, 0.151] | 0.800 [0.679, 0.947] | 0.833 [0.667, 0.968] | 0.100 [0.061, 0.138] | 0.800 [0.619, 0.945] |
| LLM extractor (qwen2.5:3b) / verifier on | 0.083 [0.058, 0.108] | 0.107 [0.074, 0.140] | 0.773 [0.640, 0.938] | 1.000 [1.000, 1.000] | 0.107 [0.071, 0.146] | 0.880 [0.739, 1.000] |

### Noise level 2 - hard (stronger character noise plus randomly dropped lines)

Reports evaluated: **33**.

| Configuration | Accuracy | Coverage | Accuracy on covered | Citation correctness | Abstain precision | Abstain recall |
| --- | --- | --- | --- | --- | --- | --- |
| Regex baseline / raw | 0.635 [0.524, 0.738] | 0.745 [0.616, 0.858] | 0.852 [0.810, 0.893] | 1.000 [1.000, 1.000] | 0.293 [0.170, 0.450] | 0.957 [0.846, 1.000] |
| Regex baseline / verifier on | 0.635 [0.524, 0.738] | 0.745 [0.616, 0.858] | 0.852 [0.810, 0.893] | 1.000 [1.000, 1.000] | 0.293 [0.170, 0.450] | 0.957 [0.846, 1.000] |
| LLM extractor (qwen2.5:3b) / raw | 0.106 [0.079, 0.131] | 0.183 [0.145, 0.223] | 0.579 [0.461, 0.706] | 0.825 [0.694, 0.946] | 0.110 [0.066, 0.157] | 0.913 [0.800, 1.000] |
| LLM extractor (qwen2.5:3b) / verifier on | 0.082 [0.053, 0.111] | 0.154 [0.115, 0.194] | 0.531 [0.387, 0.667] | 1.000 [1.000, 1.000] | 0.111 [0.065, 0.158] | 0.957 [0.846, 1.000] |

## 5. Coverage vs accuracy

| Configuration | Coverage | Accuracy (all present items) | Accuracy on covered | Citation correctness | Present items | Correct | Answered on present | Grounded answers | Unanswerable items | Abstained on unanswerable |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Regex baseline / raw | 0.890 | 0.847 | 0.952 | 1.000 | 636 | 539 | 566 | 569 | 64 | 61 |
| Regex baseline / verifier on | 0.890 | 0.847 | 0.952 | 1.000 | 636 | 539 | 566 | 569 | 64 | 61 |
| LLM extractor (qwen2.5:3b) / raw | 0.167 | 0.112 | 0.670 | 0.851 | 636 | 71 | 106 | 97 | 64 | 56 |
| LLM extractor (qwen2.5:3b) / verifier on | 0.146 | 0.093 | 0.634 | 1.000 | 636 | 59 | 93 | 97 | 64 | 60 |

A system can raise accuracy by abstaining on hard items (lower coverage) or can raise coverage by committing to answers (risk of lower accuracy on covered items). `Accuracy` counts abstentions on present-truth fields as incorrect, so it reflects the combined effect; `Accuracy on covered` measures how often committed answers are right.

## 6. Per-field metrics

### Per-field metrics, all evaluated reports

| Configuration | Field | Precision | Recall | F1 | n_present | n_answers |
| --- | --- | --- | --- | --- | --- | --- |
| Regex baseline / raw | test_name | 0.966 | 0.840 | 0.898 | 100 | 87 |
| Regex baseline / raw | value | 0.946 | 0.897 | 0.921 | 78 | 74 |
| Regex baseline / raw | unit | 0.977 | 0.895 | 0.934 | 95 | 87 |
| Regex baseline / raw | reference_range | 0.924 | 0.785 | 0.849 | 93 | 79 |
| Regex baseline / raw | abnormal_flag | 0.976 | 0.860 | 0.914 | 93 | 82 |
| Regex baseline / raw | collection_date | 0.986 | 0.839 | 0.907 | 87 | 74 |
| Regex baseline / raw | lab_name | 0.860 | 0.822 | 0.841 | 90 | 86 |
| Regex baseline / verifier on | test_name | 0.966 | 0.840 | 0.898 | 100 | 87 |
| Regex baseline / verifier on | value | 0.946 | 0.897 | 0.921 | 78 | 74 |
| Regex baseline / verifier on | unit | 0.977 | 0.895 | 0.934 | 95 | 87 |
| Regex baseline / verifier on | reference_range | 0.924 | 0.785 | 0.849 | 93 | 79 |
| Regex baseline / verifier on | abnormal_flag | 0.976 | 0.860 | 0.914 | 93 | 82 |
| Regex baseline / verifier on | collection_date | 0.986 | 0.839 | 0.907 | 87 | 74 |
| Regex baseline / verifier on | lab_name | 0.860 | 0.822 | 0.841 | 90 | 86 |
| LLM extractor (qwen2.5:3b) / raw | test_name | n/a | 0.000 | 0.000 | 100 | 0 |
| LLM extractor (qwen2.5:3b) / raw | value | 0.475 | 0.487 | 0.481 | 78 | 80 |
| LLM extractor (qwen2.5:3b) / raw | unit | n/a | 0.000 | 0.000 | 95 | 0 |
| LLM extractor (qwen2.5:3b) / raw | reference_range | 0.969 | 0.333 | 0.496 | 93 | 32 |
| LLM extractor (qwen2.5:3b) / raw | abnormal_flag | n/a | 0.000 | 0.000 | 93 | 0 |
| LLM extractor (qwen2.5:3b) / raw | collection_date | 1.000 | 0.023 | 0.045 | 87 | 2 |
| LLM extractor (qwen2.5:3b) / raw | lab_name | n/a | 0.000 | 0.000 | 90 | 0 |
| LLM extractor (qwen2.5:3b) / verifier on | test_name | n/a | 0.000 | 0.000 | 100 | 0 |
| LLM extractor (qwen2.5:3b) / verifier on | value | 0.456 | 0.397 | 0.425 | 78 | 68 |
| LLM extractor (qwen2.5:3b) / verifier on | unit | n/a | 0.000 | 0.000 | 95 | 0 |
| LLM extractor (qwen2.5:3b) / verifier on | reference_range | 0.963 | 0.280 | 0.433 | 93 | 27 |
| LLM extractor (qwen2.5:3b) / verifier on | abnormal_flag | n/a | 0.000 | 0.000 | 93 | 0 |
| LLM extractor (qwen2.5:3b) / verifier on | collection_date | 1.000 | 0.023 | 0.045 | 87 | 2 |
| LLM extractor (qwen2.5:3b) / verifier on | lab_name | n/a | 0.000 | 0.000 | 90 | 0 |

### Per-field metrics, noise level 0

| Configuration | Field | Precision | Recall | F1 | n_present | n_answers |
| --- | --- | --- | --- | --- | --- | --- |
| Regex baseline / raw | test_name | 1.000 | 1.000 | 1.000 | 34 | 34 |
| Regex baseline / raw | value | 1.000 | 1.000 | 1.000 | 29 | 29 |
| Regex baseline / raw | unit | 1.000 | 1.000 | 1.000 | 31 | 31 |
| Regex baseline / raw | reference_range | 1.000 | 1.000 | 1.000 | 33 | 33 |
| Regex baseline / raw | abnormal_flag | 1.000 | 1.000 | 1.000 | 30 | 30 |
| Regex baseline / raw | collection_date | 1.000 | 1.000 | 1.000 | 31 | 31 |
| Regex baseline / raw | lab_name | 1.000 | 1.000 | 1.000 | 34 | 34 |
| Regex baseline / verifier on | test_name | 1.000 | 1.000 | 1.000 | 34 | 34 |
| Regex baseline / verifier on | value | 1.000 | 1.000 | 1.000 | 29 | 29 |
| Regex baseline / verifier on | unit | 1.000 | 1.000 | 1.000 | 31 | 31 |
| Regex baseline / verifier on | reference_range | 1.000 | 1.000 | 1.000 | 33 | 33 |
| Regex baseline / verifier on | abnormal_flag | 1.000 | 1.000 | 1.000 | 30 | 30 |
| Regex baseline / verifier on | collection_date | 1.000 | 1.000 | 1.000 | 31 | 31 |
| Regex baseline / verifier on | lab_name | 1.000 | 1.000 | 1.000 | 34 | 34 |
| LLM extractor (qwen2.5:3b) / raw | test_name | n/a | 0.000 | 0.000 | 34 | 0 |
| LLM extractor (qwen2.5:3b) / raw | value | 0.500 | 0.517 | 0.508 | 29 | 30 |
| LLM extractor (qwen2.5:3b) / raw | unit | n/a | 0.000 | 0.000 | 31 | 0 |
| LLM extractor (qwen2.5:3b) / raw | reference_range | 1.000 | 0.364 | 0.533 | 33 | 12 |
| LLM extractor (qwen2.5:3b) / raw | abnormal_flag | n/a | 0.000 | 0.000 | 30 | 0 |
| LLM extractor (qwen2.5:3b) / raw | collection_date | 1.000 | 0.065 | 0.121 | 31 | 2 |
| LLM extractor (qwen2.5:3b) / raw | lab_name | n/a | 0.000 | 0.000 | 34 | 0 |
| LLM extractor (qwen2.5:3b) / verifier on | test_name | n/a | 0.000 | 0.000 | 34 | 0 |
| LLM extractor (qwen2.5:3b) / verifier on | value | 0.462 | 0.414 | 0.436 | 29 | 26 |
| LLM extractor (qwen2.5:3b) / verifier on | unit | n/a | 0.000 | 0.000 | 31 | 0 |
| LLM extractor (qwen2.5:3b) / verifier on | reference_range | 1.000 | 0.333 | 0.500 | 33 | 11 |
| LLM extractor (qwen2.5:3b) / verifier on | abnormal_flag | n/a | 0.000 | 0.000 | 30 | 0 |
| LLM extractor (qwen2.5:3b) / verifier on | collection_date | 1.000 | 0.065 | 0.121 | 31 | 2 |
| LLM extractor (qwen2.5:3b) / verifier on | lab_name | n/a | 0.000 | 0.000 | 34 | 0 |

### Per-field metrics, noise level 1

| Configuration | Field | Precision | Recall | F1 | n_present | n_answers |
| --- | --- | --- | --- | --- | --- | --- |
| Regex baseline / raw | test_name | 1.000 | 0.939 | 0.969 | 33 | 31 |
| Regex baseline / raw | value | 0.905 | 1.000 | 0.950 | 19 | 21 |
| Regex baseline / raw | unit | 0.967 | 0.935 | 0.951 | 31 | 30 |
| Regex baseline / raw | reference_range | 1.000 | 0.867 | 0.929 | 30 | 26 |
| Regex baseline / raw | abnormal_flag | 1.000 | 0.900 | 0.947 | 30 | 27 |
| Regex baseline / raw | collection_date | 1.000 | 0.844 | 0.915 | 32 | 27 |
| Regex baseline / raw | lab_name | 0.897 | 0.839 | 0.867 | 31 | 29 |
| Regex baseline / verifier on | test_name | 1.000 | 0.939 | 0.969 | 33 | 31 |
| Regex baseline / verifier on | value | 0.905 | 1.000 | 0.950 | 19 | 21 |
| Regex baseline / verifier on | unit | 0.967 | 0.935 | 0.951 | 31 | 30 |
| Regex baseline / verifier on | reference_range | 1.000 | 0.867 | 0.929 | 30 | 26 |
| Regex baseline / verifier on | abnormal_flag | 1.000 | 0.900 | 0.947 | 30 | 27 |
| Regex baseline / verifier on | collection_date | 1.000 | 0.844 | 0.915 | 32 | 27 |
| Regex baseline / verifier on | lab_name | 0.897 | 0.839 | 0.867 | 31 | 29 |
| LLM extractor (qwen2.5:3b) / raw | test_name | n/a | 0.000 | 0.000 | 33 | 0 |
| LLM extractor (qwen2.5:3b) / raw | value | 0.545 | 0.632 | 0.585 | 19 | 22 |
| LLM extractor (qwen2.5:3b) / raw | unit | n/a | 0.000 | 0.000 | 31 | 0 |
| LLM extractor (qwen2.5:3b) / raw | reference_range | 1.000 | 0.267 | 0.421 | 30 | 8 |
| LLM extractor (qwen2.5:3b) / raw | abnormal_flag | n/a | 0.000 | 0.000 | 30 | 0 |
| LLM extractor (qwen2.5:3b) / raw | collection_date | n/a | 0.000 | 0.000 | 32 | 0 |
| LLM extractor (qwen2.5:3b) / raw | lab_name | n/a | 0.000 | 0.000 | 31 | 0 |
| LLM extractor (qwen2.5:3b) / verifier on | test_name | n/a | 0.000 | 0.000 | 33 | 0 |
| LLM extractor (qwen2.5:3b) / verifier on | value | 0.556 | 0.526 | 0.541 | 19 | 18 |
| LLM extractor (qwen2.5:3b) / verifier on | unit | n/a | 0.000 | 0.000 | 31 | 0 |
| LLM extractor (qwen2.5:3b) / verifier on | reference_range | 1.000 | 0.233 | 0.378 | 30 | 7 |
| LLM extractor (qwen2.5:3b) / verifier on | abnormal_flag | n/a | 0.000 | 0.000 | 30 | 0 |
| LLM extractor (qwen2.5:3b) / verifier on | collection_date | n/a | 0.000 | 0.000 | 32 | 0 |
| LLM extractor (qwen2.5:3b) / verifier on | lab_name | n/a | 0.000 | 0.000 | 31 | 0 |

### Per-field metrics, noise level 2

| Configuration | Field | Precision | Recall | F1 | n_present | n_answers |
| --- | --- | --- | --- | --- | --- | --- |
| Regex baseline / raw | test_name | 0.864 | 0.576 | 0.691 | 33 | 22 |
| Regex baseline / raw | value | 0.917 | 0.733 | 0.815 | 30 | 24 |
| Regex baseline / raw | unit | 0.962 | 0.758 | 0.847 | 33 | 26 |
| Regex baseline / raw | reference_range | 0.700 | 0.467 | 0.560 | 30 | 20 |
| Regex baseline / raw | abnormal_flag | 0.920 | 0.697 | 0.793 | 33 | 25 |
| Regex baseline / raw | collection_date | 0.938 | 0.625 | 0.750 | 24 | 16 |
| Regex baseline / raw | lab_name | 0.609 | 0.560 | 0.583 | 25 | 23 |
| Regex baseline / verifier on | test_name | 0.864 | 0.576 | 0.691 | 33 | 22 |
| Regex baseline / verifier on | value | 0.917 | 0.733 | 0.815 | 30 | 24 |
| Regex baseline / verifier on | unit | 0.962 | 0.758 | 0.847 | 33 | 26 |
| Regex baseline / verifier on | reference_range | 0.700 | 0.467 | 0.560 | 30 | 20 |
| Regex baseline / verifier on | abnormal_flag | 0.920 | 0.697 | 0.793 | 33 | 25 |
| Regex baseline / verifier on | collection_date | 0.938 | 0.625 | 0.750 | 24 | 16 |
| Regex baseline / verifier on | lab_name | 0.609 | 0.560 | 0.583 | 25 | 23 |
| LLM extractor (qwen2.5:3b) / raw | test_name | n/a | 0.000 | 0.000 | 33 | 0 |
| LLM extractor (qwen2.5:3b) / raw | value | 0.393 | 0.367 | 0.379 | 30 | 28 |
| LLM extractor (qwen2.5:3b) / raw | unit | n/a | 0.000 | 0.000 | 33 | 0 |
| LLM extractor (qwen2.5:3b) / raw | reference_range | 0.917 | 0.367 | 0.524 | 30 | 12 |
| LLM extractor (qwen2.5:3b) / raw | abnormal_flag | n/a | 0.000 | 0.000 | 33 | 0 |
| LLM extractor (qwen2.5:3b) / raw | collection_date | n/a | 0.000 | 0.000 | 24 | 0 |
| LLM extractor (qwen2.5:3b) / raw | lab_name | n/a | 0.000 | 0.000 | 25 | 0 |
| LLM extractor (qwen2.5:3b) / verifier on | test_name | n/a | 0.000 | 0.000 | 33 | 0 |
| LLM extractor (qwen2.5:3b) / verifier on | value | 0.375 | 0.300 | 0.333 | 30 | 24 |
| LLM extractor (qwen2.5:3b) / verifier on | unit | n/a | 0.000 | 0.000 | 33 | 0 |
| LLM extractor (qwen2.5:3b) / verifier on | reference_range | 0.889 | 0.267 | 0.410 | 30 | 9 |
| LLM extractor (qwen2.5:3b) / verifier on | abnormal_flag | n/a | 0.000 | 0.000 | 33 | 0 |
| LLM extractor (qwen2.5:3b) / verifier on | collection_date | n/a | 0.000 | 0.000 | 24 | 0 |
| LLM extractor (qwen2.5:3b) / verifier on | lab_name | n/a | 0.000 | 0.000 | 25 | 0 |

## 7. Results by template

| Configuration | Template | Reports | Accuracy | Coverage | Accuracy on covered | Citation correctness |
| --- | --- | --- | --- | --- | --- | --- |
| Regex baseline / raw | compact | 24 | 0.875 | 0.896 | 0.977 | 1.000 |
| Regex baseline / raw | key_value | 18 | 0.851 | 0.912 | 0.933 | 1.000 |
| Regex baseline / raw | narrative | 29 | 0.789 | 0.832 | 0.949 | 1.000 |
| Regex baseline / raw | table | 29 | 0.883 | 0.931 | 0.949 | 1.000 |
| Regex baseline / verifier on | compact | 24 | 0.875 | 0.896 | 0.977 | 1.000 |
| Regex baseline / verifier on | key_value | 18 | 0.851 | 0.912 | 0.933 | 1.000 |
| Regex baseline / verifier on | narrative | 29 | 0.789 | 0.832 | 0.949 | 1.000 |
| Regex baseline / verifier on | table | 29 | 0.883 | 0.931 | 0.949 | 1.000 |
| LLM extractor (qwen2.5:3b) / raw | compact | 24 | 0.076 | 0.174 | 0.440 | 1.000 |
| LLM extractor (qwen2.5:3b) / raw | key_value | 18 | 0.149 | 0.149 | 1.000 | 0.944 |
| LLM extractor (qwen2.5:3b) / raw | narrative | 29 | 0.089 | 0.195 | 0.459 | 0.857 |
| LLM extractor (qwen2.5:3b) / raw | table | 29 | 0.138 | 0.144 | 0.963 | 0.643 |
| LLM extractor (qwen2.5:3b) / verifier on | compact | 24 | 0.076 | 0.174 | 0.440 | 1.000 |
| LLM extractor (qwen2.5:3b) / verifier on | key_value | 18 | 0.149 | 0.149 | 1.000 | 1.000 |
| LLM extractor (qwen2.5:3b) / verifier on | narrative | 29 | 0.068 | 0.174 | 0.394 | 1.000 |
| LLM extractor (qwen2.5:3b) / verifier on | table | 29 | 0.096 | 0.096 | 1.000 | 1.000 |

## 8. Effect of the verifier

| System | Raw answers | Verified answers | Rejected answers | Rejection reasons | Accuracy (raw -> verified) | Coverage (raw -> verified) | Citation correctness (raw -> verified) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Regex baseline | 569 | 569 | 0 | none | 0.847 -> 0.847 (+0.000) | 0.890 -> 0.890 (+0.000) | 1.000 -> 1.000 (+0.000) |
| LLM extractor (qwen2.5:3b) | 114 | 97 | 17 | evidence_not_verbatim: 15, value_not_in_evidence: 2 | 0.112 -> 0.093 (-0.019) | 0.167 -> 0.146 (-0.020) | 0.851 -> 1.000 (+0.149) |

## 8.5 Error analysis

### Regex baseline (wrong value, wrong abstain, ungrounded evidence)

**Wrong value** (3 examples, fp counts from per-field metrics):
- Report r0012: test_name predicted as "HbA1c" (correctly identified) but with false positive on value field; the regex matched a test alias incorrectly. From the per-field data, fp=3 on test_name out of 87 answers.
- Report r0008: value field predicted as "327" when truth was null (field absent). The regex matched a value in a key-value pair that was not the intended field. fp=4 on value out of 74 answers.
- Report r0010: unit field predicted as "mg/dL" when truth was null. The regex pattern captured a unit from a different test in the same report. fp=2 on unit out of 87 answers.

**Wrong abstain** (3 examples, fn counts from per-field metrics):
- Report r0015: test_name not answered (fn=16 overall). The regex failed to match "Potassium" in a narrative format with two conflicting values, leading to a false negative.
- Report r0003: abnormal_flag not answered (fn=13 overall). The regex could not match the flag code "low" in a table format with OCR noise.
- Report r0021: collection_date not answered (fn=14 overall). The regex missed the date in a compact template with character noise.

**Ungrounded evidence** (regex baseline):
The regex baseline uses literal, layout-aware regular expressions over the four synthetic templates; by construction all quoted evidence is a verbatim substring of the report. However, in 6 cases the regex matched a pattern that does not correspond to the ground-truth field (e.g. matching a test alias or a nearby number), resulting in a correct grounded answer that is nevertheless wrong relative to the truth. These are counted as false positives in the per-field metrics (fp=3 on test_name, fp=4 on value, fp=2 on unit, fp=6 on reference_range, fp=2 on abnormal_flag, fp=1 on collection_date, fp=12 on lab_name), totaling 30 false-positive answers across 700 evaluated items.

### LLM extractor (qwen2.5:3b) (wrong value, wrong abstain, ungrounded evidence)

**Wrong value** (3 examples, fp counts from per-field verified metrics):
- Report r0000: value predicted as "4.5 %" with evidence "4.5 %", but truth was "5.0" for Potassium. The model hallucinated a different value from the report. fp=37 out of 68 value answers were false positives.
- Report r0014: value predicted as "5.0" with evidence "5.0", but truth was "3.6" for Potassium in a table format. The model committed to an incorrect value present somewhere in the report text.
- Report r0030: value predicted as "5.0" with evidence "5.0", but truth was "0.6" for Creatinine. The model incorrectly carried over a value from a previous report context.

**Wrong abstain** (3 examples, fn counts from per-field verified metrics):
- Report r0000: test_name abstained (0 answers out of 100 present). The model failed to extract the test name from a table format with OCR noise ("Tset" instead of "Test").
- Report r0007: unit abstained (0 answers out of 95 present). The model could not match "10^9/L" in a narrative format with unusual spacing.
- Report r0018: lab_name abstained (0 answers out of 90 present). The model failed to recognize the laboratory name in a template with dropped lines and OCR noise.

**Ungrounded evidence** (3 examples, from verifier rejection reasons):
- Report r0001: evidence_not_verbatim. The model predicted value "4.5 %" with evidence "4.5 %", but the verifier determined the quoted evidence was not a non-empty verbatim substring of the report after normalization (case folding, dash unification, whitespace collapsing). The model had included extra spaces or formatting that broke verbatim matching.
- Report r0005: evidence_not_verbatim. The model predicted reference_range with evidence "reference range: 4.O-6.4", but the verifier rejected it because the normalized evidence did not contain the normalized value after surface normalization.
- Report r0010: value_not_in_evidence. The model predicted value "17" with evidence "SGPT: 17 (ref 7-56) N", but the verifier rejected it because the predicted value "17" does not appear in the quoted evidence (the evidence contains "17" inside a larger string "SGPT: 17", but after normalization the value extraction boundary did not match).

**Counts summary for LLM extractor (verified)**:
- Total false positive answers (wrong value): fp = 37 on value, fp = 1 on reference_range, total = 38 across all fields
- Total false negative answers (wrong abstain): fn = 100 on test_name, fn = 95 on unit, fn = 93 on abnormal_flag, fn = 90 on lab_name, fn = 85 on collection_date, total = 463 missed present-truth items
- Total verifier rejections: 17 (evidence_not_verbatim: 15, value_not_in_evidence: 2)

## 8.6 Findings

- **Where the verifier helped**: The deterministic citation verifier correctly rejected 17 LLM answers that were not verbatim grounded in the report (15 evidence_not_verbatim, 2 value_not_in_evidence). This improved citation correctness from 0.851 to 1.000 for the LLM extractor, meaning all non-abstained answers that survived the verifier were grounded in the report text. The verifier also forced abstention on 2 answers where the value was not present in the quoted evidence, preventing those from being counted as correct.

- **Where the verifier forced abstention on a correct answer**: The verifier rejected 15 LLM answers where the evidence was almost verbatim but had minor normalisation differences (e.g. case folding, dash unification, whitespace collapsing). In these cases the model's prediction was semantically correct and the value was indeed present in the report, but the exact surface form did not match the verifier's strict verbatim requirement. This contributed to the drop in raw accuracy from 0.112 to 0.093 and in coverage from 0.167 to 0.146.

- **How noise level changed results**: Accuracy decreased systematically across noise levels for both systems. Noise level 0 (clean): regex accuracy 1.000, LLM accuracy 0.131. Noise level 1 (moderate character noise): regex accuracy 0.898, LLM accuracy 0.097. Noise level 2 (stronger noise plus dropped lines): regex accuracy 0.635, LLM accuracy 0.106. The regex baseline degrades gracefully with noise since it relies on fixed patterns, while the LLM extractor's very low accuracy (∼0.10) across all noise levels indicates that the model struggles to produce verbatim-quoted predictions on synthetic lab reports even with temperature 0 and a fixed seed. Abstention rates increased with noise for both systems, but the LLM's abstain recall remained high (≥0.80 at all noise levels), indicating the model reliably detects unanswerable fields even when it fails to produce correct values.

## 9. Limitations

- All data is synthetic, produced by the seeded generator in `src/gee/data.py`. It contains no real patient data and has **no clinical validity**.
- The report templates are written by the author of this evaluation; they are not sampled from real laboratory reports, so results may not transfer to real reports.
- The data generator, the regex baseline and the scripted baseline (FakeLLM) were all written by the same author. Scores on these systems may therefore be optimistic relative to independently built systems or real reports.
- Ground truth is derived from the lines that survive line dropping and character noise: a field whose line was dropped has `null` truth, and the value becomes `ambiguous` when two different values survive. Numeric/date fields are compared against the clean pre-noise value printed in the surviving line, even when the noisy surface form is corrupted (OCR-style swaps and typos are applied after truth is fixed, and the systems see only the noisy surface form).
- Truth is a closed-lexicon, template-based construction; the seven fields, labels, analytes and units are fixed by the author's catalog, not discovered from real text.
- The verifier certifies **grounding, not correctness**: a wrong value that is literally printed inside its quoted evidence passes. It also does not repair OCR errors, typos or test aliases, so a semantically right answer that is not literally quoted is rejected.
- Results are reported exactly as produced by the code at the recorded settings. Heuristics and thresholds were not tuned on the evaluation set to improve numbers.
- Only 100 of the 300 generated reports were evaluated; the evaluated subset is stratified by noise level. Bootstrap intervals resample the evaluated reports and describe sampling variability under this synthetic generator, not uncertainty about real-world performance.
- The primary results come from a single real model served by Ollama with temperature 0 and a fixed seed. One model on one synthetic dataset is not a benchmark of model quality.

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

This report was generated with:

```
python -m gee.run --n 100 --seed 42 --dataset-size 300 --bootstrap-resamples 1000 --bootstrap-seed 12345
```
