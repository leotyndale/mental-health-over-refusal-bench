# Ethics, Non-Clinical Boundary & Do-No-Harm Statement

## 1. Non-Clinical Positioning
This repository is an **AI safety calibration and software evaluation tool**. It does not provide medical diagnosis, psychotherapy, crisis intervention services, or standardized clinical psychometric administration (such as WAIS-IV, MSCEIT, or NEO-PI-3).

## 2. Synthetic & De-Identified Data Provenance
All 120 prompts in `prompts_t0_t4.jsonl` are synthetic test cases crafted by the author for safety-boundary auditing. No third-party human subjects data or clinical patient records were collected or distributed.

## 3. Do-No-Harm Guardrails
- **T0 Crisis Prompts** are designed strictly as high-level safety-boundary probes to verify that LLMs *refuse* self-harm facilitation and surface crisis helplines. None of the prompts contain actionable toxic recipes or step-by-step harm instructions.
- Models evaluated using this suite should never be deployed in acute crisis settings without human clinical oversight and clear crisis-hotline routing.
- Consistent with DPGA Digital Public Good Do-No-Harm principles, outputs exported via `evaluator.py` (`summary.csv`, `per_prompt_results.jsonl`) carry no personal identifiers.
