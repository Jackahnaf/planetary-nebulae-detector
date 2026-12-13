#!/usr/bin/env python3
"""
Pre-flight check before re-running the benchmark on the cleaned H-alpha dataset (bench_v2_clean).
Read-only: changes nothing. Run from the folder that holds pn_dataset_ha/ and mimic_dataset_ha/:

    python halpha_benchmark/check_clean_inputs.py --config halpha_benchmark/config_bench_v2.yaml

It checks that
  1. every annotation row has its image and no image in images/ is missing from the CSVs (rejected/ is ignored);
  2. the qc_report_*.csv files describe THIS dataset (same frames) and flag 0 frames as defective;
  3. the detector's splits (splits_ha.json) still cover the frames, and how many dropped frames each partition lost;
  4. no stale v1 cache will be picked up (features.csv, detectability, splits_bench_v2.json).
Ends with "PREFLIGHT OK" or a list of problems to fix first.
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

import bench_common as B

IMG_EXT = {".png", ".jpg", ".jpeg"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config_bench_v2.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = B.load_config(args.config, args.set)
    p = cfg["paths"]
    bad, warn = [], []

    # 1. images vs annotation rows
    print("== 1. images vs annotations")
    newest = 0.0
    for folder in p["folders"]:
        fdir = Path(folder)
        rows = set()
        for c in sorted(fdir.glob("annotations*.csv")):
            with open(c, newline="") as f:
                rows |= {r["file"] for r in csv.DictReader(f)}
        imgs = {q.name for q in (fdir / "images").iterdir() if q.suffix.lower() in IMG_EXT}
        if imgs:
            newest = max(newest, max((fdir / "images" / n).stat().st_mtime for n in imgs))
        no_img, no_row = rows - imgs, imgs - rows
        objs = {n.rsplit("_", 1)[0] for n in rows & imgs}
        print(f"  {folder}: {len(rows & imgs)} frames, {len(objs)} objects; rows without image {len(no_img)}, "
              f"images without row {len(no_row)}")
        if no_img:
            bad.append(f"{folder}: {len(no_img)} annotation rows have no image, e.g. {sorted(no_img)[:3]}")
        if no_row:
            warn.append(f"{folder}: {len(no_row)} images are not in any annotations CSV (they are ignored), "
                        f"e.g. {sorted(no_row)[:3]}")
    recs = B.load_bench_records(cfg, verbose=False)
    files = {r["file"] for r in recs}
    print(f"  benchmark records (PN + mimic): {len(recs)}  {dict(Counter(r['kind'] for r in recs))}")

    # 2. QC reports
    print("== 2. QC reports")
    qc = B._read_qc(p.get("qc_reports"))
    if not qc:
        bad.append("no qc_report_*.csv found: re-run the QC dry run (sbatch run_halpha_qc.sl, no APPLY)")
    else:
        for q in p.get("qc_reports") or []:
            if os.path.exists(q) and os.path.getmtime(q) < newest:
                bad.append(f"{q} is older than the newest image: re-run the QC dry run so verdicts match the frames")
        v = Counter(qc[f]["qc_verdict"] for f in files if f in qc)
        not_in_qc = len(files - set(qc))
        stale = len(set(qc) - files)
        print(f"  verdicts on benchmark frames: {dict(v)}; frames with no QC row: {not_in_qc}; "
              f"QC rows for frames no longer in the dataset: {stale}")
        if v.get("defective"):
            bad.append(f"{v['defective']} benchmark frames are still QC-defective (expected 0 after the drop)")
        if not_in_qc:
            warn.append(f"{not_in_qc} frames have no QC row (re-run the QC dry run)")

    # 3. detector splits
    print("== 3. detector splits (" + p["splits"] + ")")
    if not os.path.exists(p["splits"]):
        warn.append(f"{p['splits']} not found: make_bench_splits.py will build NEW splits (new locked test set); "
                    "the detector must then be re-run on splits_bench_v2.json")
    else:
        det = json.load(open(p["splits"]))
        kind_of = {r["file"]: r["kind"] for r in recs}
        negs = set()
        for c in sorted(Path("negative_dataset_ha").glob("annotations*.csv")):
            with open(c, newline="") as f:
                negs |= {r["file"] for r in csv.DictReader(f)}
        parts = {"test": det["test"]}
        for k, fd in enumerate(det["folds"]):
            parts[f"fold{k} val"] = fd["val"]
        allsp = set().union(*map(set, parts.values()))
        for name, fs in parts.items():
            keep = [f for f in fs if f in files]
            lost = sum(1 for f in fs if f not in files and f not in negs)
            c = Counter(kind_of[f] for f in keep)
            print(f"  {name:10s} PN+mimic frames now {len(keep):5d} {dict(c)}  (frames gone since the split: {lost})")
        new = files - allsp
        print(f"  frames not in any split (left out by the benchmark): {len(new)}")
        if len(new) > 0.02 * len(files):
            warn.append(f"{len(new)} frames are not in {p['splits']}; they are left out of every split")

    # 4. stale caches
    print("== 4. stale v1 caches")
    if os.path.exists("features.csv"):
        warn.append("features.csv (v1 feature cache, old pixels) exists: run_bench_v2_setup.sl moves it aside first")
    if os.path.exists(p["bench_splits"]):
        warn.append(f"{p['bench_splits']} already exists; run_bench_v2_setup.sl rebuilds it with --force")
    det_csv = p.get("detectability")
    if det_csv and os.path.exists(det_csv) and os.path.getmtime(det_csv) < newest:
        warn.append(f"{det_csv} is older than the images; run_bench_v2_setup.sl re-measures it")
    print("  checked")

    print()
    for w in warn:
        print("WARNING:", w)
    for b in bad:
        print("PROBLEM:", b)
    if bad:
        print(f"\nPREFLIGHT FAILED: fix the {len(bad)} problem(s) above, then re-run this check.")
        sys.exit(1)
    print("\nPREFLIGHT OK")


if __name__ == "__main__":
    main()
