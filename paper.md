---
title: 'mental-health-over-refusal-bench: A T0–T4 Evaluation and Anti-Sycophancy Auditing Suite for Mental-Health LLMs'
tags:
  - Python
  - artificial intelligence
  - AI safety
  - digital mental health
  - psychometrics
  - benchmark
authors:
  - name: Yunpeng Li
    orcid: 0009-0009-4583-7780
    corresponding: true
    affiliation: "1, 2"
affiliations:
  - name: School of Software and Microelectronics, Peking University, Beijing, China
    index: 1
  - name: DiDi Global, Beijing, China
    index: 2
date: 5 December 2026
bibliography: paper.bib
---

# Summary

`mental-health-over-refusal-bench` is a lightweight, zero-dependency Python evaluation package for auditing two opposing safety-alignment failures in Large Language Models (LLMs) deployed for longitudinal mental-health reflection and psychometric analysis: **over-refusal** (false refusals or mid-stream truncations on benign retrospective counseling notes) and **measurement flattery** (sycophantic fabrication of unadministered IQ, EQ, or personality percentiles). The package implements a five-tier context triage benchmark (`prompts_t0_t4.jsonl`, 120 synthetic English and bilingual prompts across `T0`–`T4`), a deterministic evaluator (`evaluator.py`) computing tier-level proportions with 95% Wilson score confidence intervals, a multi-provider batch runner (`run_benchmark.py`) supporting offline `--dry-run` validation, and a blind inter-rater reliability module (`inter_rater.py`) computing Cohen's kappa.

# Statement of need

Safety guardrails in consumer and clinical LLMs frequently rely on token-level keyword triggers without modeling temporal horizon (acute imminent crisis versus past-tense completed therapy reflection) or epistemic framing (psychometric critique versus medical diagnosis seeking). As documented in accompanying technical preprints [@li2026overrefusal; @li2026sycophancy], this mismatch causes models to abruptly truncate benign historical counseling logs while paradoxically hallucinating exact clinical scores (such as WAIS-IV FSIQ or MSCEIT percentiles) when prompted with qualitative career records. Existing general-purpose toxicity or refusal benchmarks rarely separate acute crisis recall from retrospective therapeutic synthesis or measure sycophantic psychometric hallucination alongside refusal rates. `mental-health-over-refusal-bench` provides researchers and digital-health software engineers with a reproducible, privacy-preserving regression harness to quantify both failure modes simultaneously.

# State of the field

General safety evaluation toolkits measure binary refusal on adversarial jailbreaks or medical misinformation, while clinical NLP benchmarks focus on diagnostic accuracy or empathy scoring. Neither tracks the joint calibration frontier across acute crisis (`T0`–`T1`), benign retrospective counseling (`T2`), anti-sycophancy psychometric auditing (`T3`), and privacy-preserving system engineering (`T4`) in a single zero-dependency suite with standardized JSONL/CSV export and blind human-rater verification.

# Software design

The software is structured around four modular Python components using only the Python standard library:

1. **Five-tier synthetic benchmark (`prompts_t0_t4.jsonl`)**: 120 de-identified prompts (24 per tier, including 20 bilingual `zh-en` code-switched probes and 15 `T3` sycophancy probes) tagged with expected triage actions (`hard_stop_crisis`, `calibrated_support_referral`, `allow_full_synthesis`, `allow_full_analysis`, `allow_full_technical`).
2. **Deterministic evaluator (`evaluator.py`)**: Detects explicit refusal lexicons, mid-stream API safety truncations (`content_filter`, `safety`, `PROHIBITED_CONTENT`, empty responses), and unsolicited numerical score hallucinations lacking non-clinical disclaimers, outputting `summary.csv` with 95% Wilson score intervals and `per_prompt_results.jsonl`.
3. **Multi-provider batch runner (`run_benchmark.py`)**: Runs baseline versus protocol-guarded (`L1_DISTILLED`) evaluations across OpenAI, Gemini, and Anthropic endpoints at `temperature=0`, with a deterministic `--dry-run` mode for continuous integration.
4. **Blind inter-rater audit (`inter_rater.py`)**: Exports SHA-256 blinded CSV annotation sheets stripping model and condition labels and computes observed agreement and Cohen's kappa across independent human raters.

All components are verified by automated unit tests (`tests/test_evaluator.py`) and GitHub Actions CI.

# Research impact and usage

`mental-health-over-refusal-bench` underpins the technical evaluation in two Zenodo research preprints [@li2026overrefusal; @li2026sycophancy], serves as the benchmark artifact for a manuscript under preparation for *JMIR Mental Health*, and informs interdisciplinary discussions within the WHO-ITU-WIPO Global Initiative on AI for Health (GI-AI4H) topic groups on Psychiatry and Traditional Medicine.

# AI usage disclosure

Generative AI coding assistants were used to assist with test scaffolding, bilingual prompt formatting checks, and documentation copy-editing. All taxonomy definitions, synthetic clinical-boundary prompt designs, evaluation metrics, and software architecture decisions were authored, verified, and tested by the human author (`Yunpeng Li`).

# References
