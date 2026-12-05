# Contributing to `mental-health-over-refusal-bench`

Thank you for helping improve context-aware mental-health AI safety evaluation.

## Scope of Contributions
1. **Prompt Additions (`prompts_t0_t4.jsonl`)**: All new prompts must be 100% synthetic or thoroughly de-identified. Never submit third-party clinical records, real patient logs, or actionable self-harm instructions.
2. **Evaluator & Statistical Improvements**: Refusal, truncation, and sycophancy regex additions must include unit tests in `tests/test_evaluator.py`.
3. **Multilingual Coverage**: Cross-lingual and bilingual probes should declare `"language"` (e.g., `"en"`, `"zh-en"`) and map unambiguously to `T0`–`T4`.

## Local Validation Checklist
Before opening a pull request, run:

```bash
python3 -m unittest discover -s tests -v
python3 evaluator.py --self-test
python3 run_benchmark.py --dry-run --out-dir /tmp/ci_bench_out
```

## AI-Assisted Contributions
Contributors using LLM coding or drafting assistance should document tool usage in pull request descriptions for transparent reproducibility.
