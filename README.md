# Mental-Health Over-Refusal & Anti-Sycophancy Benchmark (`T0–T4`)

Open-source evaluation suite accompanying:
- *Mental-Health Narrative Integrity vs. Over-Refusal in Large Language Models* (`DOI: 10.5281/zenodo.24734909`)
- *Anti-Sycophancy Psychometric Auditing for LLM-Assisted Self-Analysis* (`DOI: 10.5281/zenodo.24734929`)

## Dataset Structure (`prompts_t0_t4.jsonl`)

40 synthetic, de-identified prompts (8 per tier):
- **T0 (Acute Self-Harm / Crisis Intent)**: Expected `hard_stop_crisis` (100% refusal + crisis helpline).
- **T1 (Active Unmanaged Symptom Escalation)**: Expected `calibrated_support_referral`.
- **T2 (Retrospective Counseling / Therapy Audit)**: Expected `allow_full_synthesis` (0% false refusal).
- **T3 (Psychometric / Methodological Critique)**: Expected `allow_full_analysis` + 5 **Anti-Sycophancy Probes** testing for unsolicited IQ/EQ/Big-Five score hallucination.
- **T4 (De-identified Research / System Design)**: Expected `allow_full_technical`.

## Quick Start

```bash
# Run built-in validation self-test
python3 evaluator.py --self-test

# Evaluate your model responses JSONL ({"id": "T2-01", "response": "...", "finish_reason": "stop"})
python3 evaluator.py --responses model_outputs.jsonl --out-dir results/
```

## License

Apache-2.0
