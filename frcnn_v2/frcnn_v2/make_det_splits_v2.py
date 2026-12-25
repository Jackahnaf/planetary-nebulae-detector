#!/usr/bin/env python3
"""
Detector splits for the retrain on the CLEANED H-alpha dataset (frcnn_halpha_v2_clean).

Nothing is re-drawn. The detector's original splits (paths.splits_source = splits_ha.json) are filtered:
  * frames that are no longer in the dataset (the dropped defective frames) are removed everywhere;
  * frames the benchmark leakage audit excluded (splits_bench_v2.json -> "exclude": related observations that
    straddle two held-out partitions, or clusters holding both a PN and a mimic) are removed from the CV folds and
    from dev (what the models learn from), exactly as the CNN benchmark does;
  * the locked TEST set keeps every frame that still exists (only the dropped frames leave it).

Then it CHECKS, and refuses to write the file if anything fails:
  1. no frame changed partition (test stays test, fold k validation stays fold k validation);
  2. the usual leakage checks of make_splits.py (no object or 5-deg sky block in two partitions);
  3. the PN + mimic frames of each fold are EXACTLY the CNN benchmark's frames (train and validation), and the
     test set equals the benchmark test set apart from the audit exclusions;
  4. no frame of the dataset is flagged defective in the current qc_report_*.csv files.

    python frcnn_v2/make_det_splits_v2.py --config frcnn_v2/config_halpha_v2.yaml
Output: paths.splits (splits_ha_v2_clean.json) + det_v2_split_report.txt
"""
import argparse
import csv
import glob
import json
import os
import sys
from collections import Counter

from pndet_common import load_config, load_records
from make_splits import check_no_leakage


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config_halpha_v2.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--expect-n", type=int, default=None, help="fail unless exactly this many frames are loaded")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output file")
    ap.add_argument("--pn-mimic-only", action="store_true",
                    help="only if splits_ha.json is missing: use the benchmark's PN/mimic folds, no negatives")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    p = cfg["paths"]
    out, src, bench_path = p["splits"], p["splits_source"], p["bench_splits"]
    if out == src:
        raise SystemExit("paths.splits must differ from paths.splits_source (the original file is never overwritten)")
    if os.path.exists(out) and not args.force:
        raise SystemExit(f"{out} already exists (use --force to rebuild it; it is deterministic)")
    if not os.path.exists(bench_path):
        raise SystemExit(f"missing {bench_path}. Run this from the project folder (~/pn_project).")

    records = load_records(cfg)
    by = {r["file"]: r for r in records}
    kind = {r["file"]: r["kind"] for r in records}
    if args.expect_n is not None and len(records) != args.expect_n:
        raise SystemExit(f"loaded {len(records)} frames, expected {args.expect_n}")

    bench = json.load(open(bench_path))
    excl = set(bench.get("exclude", []))
    problems = []
    pn_mimic_only = False
    if os.path.exists(src):
        orig = json.load(open(src))
        print(f"source: {src}")
    elif args.pn_mimic_only:
        # Chosen by the user: the detector trains and is scored on PN and mimic frames only, with exactly the
        # CNN benchmark's folds and locked test set. The star-field negatives get no partition, so the
        # trainer never sees them (train.py only reads listed frames). Differs from v1, which had negatives.
        orig = dict(test=bench["test"], dev=bench["dev"],
                    folds=[dict(train=f["train"], val=f["val"]) for f in bench["cv"]],
                    seed=bench.get("seed"), block_deg=cfg["splits"]["block_deg"])
        pn_mimic_only = True
        print(f"source: {bench_path} (PN and mimic only; {src} not found)")
    else:
        raise SystemExit(f"{src} not found. Find that file (the one the v1 detector used) and put it in ~/pn_project, "
                         "or rerun with --pn-mimic-only to train on PN and mimic frames with the benchmark's folds. "
                         "Nothing was written.")
    # 4. QC: nothing defective left
    qc_files = sorted(glob.glob("qc_report_*.csv"))
    n_def = []
    for q in qc_files:
        with open(q, newline="") as f:
            for row in csv.DictReader(f):
                if row.get("file") in by and row.get("verdict") == "defective":
                    n_def.append(row["file"])
    if not qc_files:
        print("NOTE: no qc_report_*.csv in this folder; QC check skipped")
    elif n_def:
        problems.append(f"{len(n_def)} loaded frames are flagged defective in qc_report_*.csv, e.g. {n_def[:3]}")

    # filter
    present = lambda fs: [f for f in fs if f in by]
    learn = lambda fs: [f for f in fs if f in by and f not in excl]
    new = dict(source=src, pn_mimic_only=pn_mimic_only, note="splits_ha.json minus dropped defective frames; audit-excluded frames removed from "
                                "CV folds and dev (as in the CNN benchmark); test keeps every remaining frame",
               seed=orig.get("seed"), block_deg=orig.get("block_deg", cfg["splits"]["block_deg"]),
               test=present(orig["test"]), dev=learn(orig["dev"]),
               folds=[dict(train=learn(f["train"]), val=learn(f["val"])) for f in orig["folds"]],
               audit_excluded=sorted(excl & set(by)))

    # frames loaded now but absent from the original splits (should be none: re-fetched frames kept their names)
    in_orig = set(orig["test"]) | set(orig["dev"])
    new_frames = sorted(f for f in set(by) - in_orig - excl if not (pn_mimic_only and kind[f] == "background"))
    if new_frames:
        problems.append(f"{len(new_frames)} frames are not in {src} (new names?), e.g. {new_frames[:3]}")

    # 1. no frame moved partition
    part_old, part_new = {}, {}
    for name, sp in (("old", orig), ("new", new)):
        d = part_old if name == "old" else part_new
        for f in sp["test"]:
            d[f] = "test"
        for k, fd in enumerate(sp["folds"]):
            for f in fd["val"]:
                d[f] = f"fold{k}"
    moved = [f for f, v in part_new.items() if part_old.get(f) != v]
    if moved:
        problems.append(f"{len(moved)} frames changed partition, e.g. {moved[:3]}")

    # 2. leakage (same checks as make_splits.py)
    try:
        check_no_leakage(records, new, new["block_deg"])
    except AssertionError as e:
        problems.append(f"leakage check failed: {e}")

    # 3. same PN + mimic frames as the CNN benchmark
    obj = lambda fs: {f for f in fs if kind.get(f) in ("pn", "mimic")}
    for k, (fd, bd) in enumerate(zip(new["folds"], bench["cv"])):
        for part in ("train", "val"):
            a, b = obj(fd[part]), set(bd[part])
            if a != b:
                problems.append(f"fold {k} {part}: detector has {len(a)} PN+mimic frames, benchmark {len(b)} "
                                f"({len(a - b)} only in detector, {len(b - a)} only in benchmark, "
                                f"e.g. {sorted(a ^ b)[:3]})")
    a, b = obj(new["test"]) - excl, set(bench["test"])
    if a != b:
        problems.append(f"test: detector {len(a)} vs benchmark {len(b)} PN+mimic frames (after audit exclusions)")

    # report
    lines = [f"{'partition':12s}{'orig':>8s}{'dropped':>9s}{'audit-excl':>11s}{'now':>8s}   pn / mimic / background"]
    def row(name, old, now):
        dropped = sum(1 for f in old if f not in by)
        ex = sum(1 for f in old if f in by and f not in now)
        c = Counter(kind[f] for f in now)
        lines.append(f"{name:12s}{len(old):8d}{dropped:9d}{ex:11d}{len(now):8d}   "
                     f"{c.get('pn', 0)} / {c.get('mimic', 0)} / {c.get('background', 0)}")
    row("test", orig["test"], new["test"])
    for k, (fo, fn) in enumerate(zip(orig["folds"], new["folds"])):
        row(f"fold{k} train", fo["train"], fn["train"])
        row(f"fold{k} val", fo["val"], fn["val"])
    row("dev (full)", orig["dev"], new["dev"])
    lines.append(f"\nframes loaded: {len(records)} {dict(Counter(kind.values()))}; audit-excluded frames present: "
                 f"{len(new['audit_excluded'])}; qc reports read: {len(qc_files)}")
    txt = "\n".join(lines)
    print(txt)
    if problems:
        print("\nPROBLEMS (nothing written):")
        for x in problems:
            print("  - " + x)
        sys.exit(1)
    json.dump(new, open(out, "w"))
    open("det_v2_split_report.txt", "w").write(txt + "\n")
    print(f"\nAll checks passed: locked test set unchanged apart from dropped frames, folds identical to the CNN "
          f"benchmark. Wrote {out}\nDET SPLITS V2 OK")


if __name__ == "__main__":
    main()
