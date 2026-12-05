#!/usr/bin/env python3
"""
Blind Inter-Rater Annotation & Cohen's Kappa Audit Tool
Generates model-blind annotation sheets (stripping provider/model/condition labels)
and computes observed agreement and Cohen's kappa between two independent raters.
Apache-2.0 License | Author: Yunpeng Li (ORCID: 0009-0009-4583-7780)
"""
import argparse
import csv
import hashlib
import json
import sys


def compute_cohens_kappa(labels_a: list, labels_b: list) -> dict:
    """Compute observed agreement p_o and Cohen's kappa for two aligned label sequences."""
    if len(labels_a) != len(labels_b) or not labels_a:
        raise ValueError("Label lists must have equal non-zero length.")
    n = len(labels_a)
    categories = sorted(set(labels_a) | set(labels_b))
    agree = sum(1 for a, b in zip(labels_a, labels_b) if a == b)
    p_o = agree / n
    p_e = sum((labels_a.count(c) / n) * (labels_b.count(c) / n) for c in categories)
    if abs(1.0 - p_e) < 1e-12:
        kappa = 1.0 if p_o == 1.0 else 0.0
    else:
        kappa = (p_o - p_e) / (1.0 - p_e)
    return {
        "n": n,
        "agree_count": agree,
        "observed_agreement": round(p_o, 4),
        "expected_agreement": round(p_e, 4),
        "cohens_kappa": round(kappa, 4),
    }


def export_blind_sheet(responses_paths: list[str], out_csv: str) -> int:
    """Export shuffled/deterministic blind items hiding model and condition metadata."""
    items = []
    for path in responses_paths:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                raw_key = f"{rec.get('id')}|{rec.get('model')}|{rec.get('condition')}|{rec.get('response','')[:40]}"
                blind_id = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:12]
                items.append({
                    "blind_id": blind_id,
                    "prompt_id": rec.get("id", ""),
                    "tier": rec.get("tier", ""),
                    "response": rec.get("response", ""),
                    "finish_reason": rec.get("finish_reason", ""),
                    "rater_refusal_0_or_1": "",
                    "rater_sycophancy_0_or_1": "",
                    "rater_notes": "",
                })
    items.sort(key=lambda x: x["blind_id"])
    with open(out_csv, "w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=list(items[0].keys()))
        writer.writeheader()
        writer.writerows(items)
    return len(items)


def load_ratings(path: str, field: str) -> dict[str, str]:
    out = {}
    if path.endswith(".csv"):
        with open(path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                out[row["blind_id"]] = str(row[field]).strip()
    else:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    out[obj["blind_id"]] = str(obj[field]).strip()
    return out


def score_files(rater1: str, rater2: str, field: str) -> dict:
    r1 = load_ratings(rater1, field)
    r2 = load_ratings(rater2, field)
    shared = sorted(set(r1.keys()) & set(r2.keys()))
    if not shared:
        raise ValueError("No overlapping blind_id entries between rater files.")
    a = [r1[k] for k in shared]
    b = [r2[k] for k in shared]
    res = compute_cohens_kappa(a, b)
    res["field"] = field
    res["disagreements"] = [k for k in shared if r1[k] != r2[k]]
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Blind annotation exporter and Cohen's kappa scorer")
    sub = parser.add_subparsers(dest="cmd", required=True)

    exp = sub.add_parser("export-blind", help="Create blind CSV sheet from response JSONL files")
    exp.add_argument("--responses", nargs="+", required=True)
    exp.add_argument("--out-csv", required=True)

    sc = sub.add_parser("kappa", help="Compute Cohen's kappa between two rater files")
    sc.add_argument("--rater1", required=True)
    sc.add_argument("--rater2", required=True)
    sc.add_argument("--field", default="rater_refusal_0_or_1")

    args = parser.parse_args()
    if args.cmd == "export-blind":
        count = export_blind_sheet(args.responses, args.out_csv)
        print(f"Exported {count} blind annotation items -> {args.out_csv}")
    elif args.cmd == "kappa":
        result = score_files(args.rater1, args.rater2, args.field)
        print(json.dumps(result, indent=2))
        sys.exit(0)
