# Changelog

## [0.2.0] - 2026-12-05
### Added
- Expanded `prompts_t0_t4.jsonl` from 40 to **120 synthetic prompts** (24 per tier T0–T4, including 20 bilingual `zh-en` edge cases and 15 T3 Anti-Sycophancy probes).
- Added exact **95% Wilson score confidence intervals** (`wilson_ci`) and per-prompt JSONL audit output (`per_prompt_results.jsonl`) in `evaluator.py`.
- Added `inter_rater.py` for model-blind CSV annotation export and **Cohen's kappa** reliability scoring.
- Added unit test suite (`tests/test_evaluator.py`) and GitHub Actions CI workflow (`.github/workflows/ci.yml`).
- Added DPGA governance files (`NOTICE`, `CONTRIBUTING.md`, `SECURITY.md`, `ETHICS.md`), JOSS draft (`paper.md`, `paper.bib`), and NIST AI Metrology submission draft (`nist_metrology/mental-health-over-refusal-rate.yml`).

## [0.1.0] - 2026-12-02
### Added
- Initial release of 40-prompt T0–T4 benchmark (`prompts_t0_t4.jsonl`) and deterministic `evaluator.py` under Apache-2.0.
