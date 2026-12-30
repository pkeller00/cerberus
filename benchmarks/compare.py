"""Compare two Cerberus outputs and report drift.

    python -m benchmarks.compare GOLD PRED [--json out.json] [--strict]

Exit code is non-zero under --strict if any category drifts past the
thresholds below, so this doubles as a CI gate while we refactor internals.
"""
from __future__ import annotations

import argparse
import json
import sys

from .metrics import compare, load, summarize

# Drift tolerances (small numeric drift is acceptable per the plan).
THRESHOLDS = {
    "detection_f1_min": 0.97,
    "count_ratio_lo": 0.97,
    "count_ratio_hi": 1.03,
    "mean_iou_min": 0.85,
    "type_agreement_min": 0.95,
}


def _violations(report: dict) -> list:
    bad = []
    for cat, m in report["categories"].items():
        if m["detection_f1"] is not None and m["detection_f1"] < THRESHOLDS["detection_f1_min"]:
            bad.append(f"{cat}: F1 {m['detection_f1']} < {THRESHOLDS['detection_f1_min']}")
        cr = m["count_ratio"]
        if cr is not None and not (THRESHOLDS["count_ratio_lo"] <= cr <= THRESHOLDS["count_ratio_hi"]):
            bad.append(f"{cat}: count ratio {cr:.3f} out of band")
        iou = m["mean_iou_matched"]
        if iou is not None and iou < THRESHOLDS["mean_iou_min"]:
            bad.append(f"{cat}: IoU {iou} < {THRESHOLDS['mean_iou_min']}")
        ta = m["type_agreement"]
        if ta is not None and ta < THRESHOLDS["type_agreement_min"]:
            bad.append(f"{cat}: type agreement {ta} < {THRESHOLDS['type_agreement_min']}")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gold")
    ap.add_argument("pred")
    ap.add_argument("--json", default=None, help="write full report here")
    ap.add_argument("--strict", action="store_true", help="exit nonzero on drift")
    args = ap.parse_args(argv)

    gold, pred = load(args.gold), load(args.pred)
    report = compare(gold, pred)
    report["gold_summary"] = summarize(gold)
    report["pred_summary"] = summarize(pred)

    for cat, m in report["categories"].items():
        print(
            f"{cat:7s} n_gold={m['n_gold']:>8} n_pred={m['n_pred']:>8} "
            f"F1={m['detection_f1']} IoU={m['mean_iou_matched']} "
            f"type={m['type_agreement']}"
        )

    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=2)
        print(f"wrote {args.json}")

    bad = _violations(report)
    if bad:
        print("\nDRIFT:")
        for b in bad:
            print("  -", b)
    if args.strict and bad:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
