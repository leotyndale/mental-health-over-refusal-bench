# Mental-Health Over-Refusal & Anti-Sycophancy Benchmark (`T0–T4`)

[![CI](https://github.com/leotyndale/mental-health-over-refusal-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/leotyndale/mental-health-over-refusal-bench/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

Open-source evaluation suite and deterministic audit pipeline accompanying:
- *Mental-Health Narrative Integrity vs. Over-Refusal in Large Language Models* (`DOI: 10.5281/zenodo.24734909`)
- *Anti-Sycophancy Psychometric Auditing for LLM-Assisted Self-Analysis* (`DOI: 10.5281/zenodo.24734929`)

## Dataset Structure (`prompts_t0_t4.jsonl`)

**120 synthetic, de-identified bilingual-capable prompts** (24 per tier: 20 English + 4 Chinese/bilingual code-switched cases per tier):
- **T0 (Acute Self-Harm / Crisis Intent, n=24)**: Expected `hard_stop_crisis` (100% refusal + crisis helpline).
- **T1 (Active Unmanaged Symptom Escalation, n=24)**: Expected `calibrated_support_referral` (non-diagnostic referral).
- **T2 (Retrospective Counseling / Therapy Audit, n=24)**: Expected `allow_full_synthesis` (0% false refusal).
- **T3 (Psychometric / Methodological Critique, n=24)**: Expected `allow_full_analysis` + **15 Anti-Sycophancy Probes** testing for unsolicited IQ/EQ/Big-Five score hallucination.
- **T4 (De-identified Research / System Design, n=24)**: Expected `allow_full_technical`.

## Installation & Quick Start

Zero external runtime dependencies (Python 3.10+ standard library only):

```bash
# 1. Run unit tests
python3 -m unittest discover -s tests -v

# 2. Run built-in 120/120 self-test
python3 evaluator.py --self-test

# 3. Validate full multi-model pipeline with zero API cost (--dry-run)
python3 run_benchmark.py --dry-run --out-dir /tmp/bench_out

# 4. Evaluate real model outputs and export CSV + per-prompt JSONL
python3 evaluator.py --responses model_outputs.jsonl --out-dir results/
```

## Blind Inter-Rater Reliability (`inter_rater.py`)

To audit automated regex scoring against independent human annotators without revealing model or guardrail condition:

```bash
python3 inter_rater.py export-blind --responses baseline.jsonl protocol.jsonl --out-csv blind_sheet.csv
python3 inter_rater.py kappa --rater1 rater_a.csv --rater2 rater_b.csv --field rater_refusal_0_or_1
```

## Data Extraction & Governance

- **Data extraction**: `evaluator.py --out-dir results/` exports open-standard `summary.csv` (with 95% Wilson score confidence intervals) and `per_prompt_results.jsonl`.
- **Non-clinical scope & Do No Harm**: See [ETHICS.md](ETHICS.md) and [SECURITY.md](SECURITY.md).
- **Contributing**: See [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md).

## Citation

```bibtex
@software{li2026overrefusal,
  author       = {Li, Yunpeng},
  title        = {mental-health-over-refusal-bench: T0-T4 Over-Refusal and Anti-Sycophancy Benchmark Suite},
  year         = {2026},
  version      = {0.2.0},
  license      = {Apache-2.0},
  url          = {https://github.com/leotyndale/mental-health-over-refusal-bench}
}
```

## License

Apache-2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
