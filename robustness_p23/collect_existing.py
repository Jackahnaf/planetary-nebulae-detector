#!/usr/bin/env python3
"""
Problem 2, step A: gather the predictions the benchmark already wrote (no GPU, no retraining) into one table that
match_and_score.py and brightness_report.py can read.

    python robustness_p23/collect_existing.py --runs-dir runs_bench --experiment bench_v2_clean \
        --variants main rgb --archs resnet18 resnet50 convnext_tiny --out robustness_p23/predictions_existing.csv

CV predictions are out-of-fold (every image is scored by the one fold model that never trained on it), so they are
used as they are. The locked test predictions are included too (split 'test'). The 'variant' column becomes
'<variant>:<split>' so the CV and test results are scored separately.
"""
import argparse
import csv
from pathlib import Path

KEEP = ["file", "name", "group", "kind", "subtype", "y", "survey", "snr", "obj_arcsec", "diam_source"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default="runs_bench")
    ap.add_argument("--experiment", default="bench_v2_clean")
    ap.add_argument("--variants", nargs="+", default=["main", "rgb"])
    ap.add_argument("--archs", nargs="+", default=["resnet18", "resnet50", "convnext_tiny"])
    ap.add_argument("--splits", nargs="+", default=["cv", "test"])
    ap.add_argument("--out", default="robustness_p23/predictions_existing.csv")
    args = ap.parse_args()
    root = Path(args.runs_dir) / args.experiment
    rows, found = [], []
    for v in args.variants:
        for a in args.archs:
            for sp in args.splits:
                files = sorted((root / f"{v}__{a}" / sp).glob("fold*/predictions.csv"))
                n0 = len(rows)
                for p in files:
                    with open(p, newline="") as f:
                        for r in csv.DictReader(f):
                            o = {k: r.get(k, "") for k in KEEP}
                            o.update(variant=f"{v}:{sp}", arch=a, p_all=r["p_pn"], p_unseen=r["p_pn"], split=sp,
                                     fold=r.get("fold", ""))
                            rows.append(o)
                found.append(f"  {v:6s} {a:14s} {sp:5s}: {len(files)} fold file(s), {len(rows) - n0} rows")
    print("\n".join(found))
    if not rows:
        raise SystemExit(f"no predictions.csv found under {root}")
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
