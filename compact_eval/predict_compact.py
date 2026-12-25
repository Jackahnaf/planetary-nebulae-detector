#!/usr/bin/env python3
"""
Step 4a (GPU or CPU, Longleaf): score the compact PN / mimic images with the ALREADY TRAINED benchmark models.
Nothing is retrained. Run from the folder that holds halpha_benchmark's code (bench_common.py, bench_torch.py ...).

    python predict_compact.py --config config_compact.yaml --train-config config_bench_v2.yaml \
        --runs-dir runs_bench --experiment bench_v2_clean \
        --variants main rgb --archs resnet18 resnet50 convnext_tiny --out compact_eval/predictions_compact.csv

For each model it loads the best checkpoint of each of the four CV folds (runs_bench/<exp>/<variant>__<arch>/cv/fold<k>/best.pt)
and scores every compact image with all four. A fold model has seen about three quarters of the development sky, so an
object is only scored by the fold models whose TRAINING data did not contain its 5-degree sky block:

    p_fold0..p_fold3   score from each fold model
    elig0..elig3       1 if that fold model never trained on the object's sky block
    p_unseen           mean over the eligible folds (empty if none)   <- the number the analysis uses
    p_all              mean over all four folds (kept only as a fallback; can reuse training sky)

The sky blocks come from the same 5-degree grid as make_bench_splits.py, and the training files of each fold from
splits_bench_v2.json (after its audit exclusions), so this is the same definition of 'seen' the main paper used.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

import bench_common as B
import bench_torch as T


def block_id(rec, block_deg=5.0):
    l, b = B.radec_to_lb(rec["ra"], rec["dec"])
    return f"{int(l // block_deg)}_{int((b + 90.0) // block_deg)}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config_compact.yaml")
    ap.add_argument("--train-config", default="config_bench_v2.yaml")
    ap.add_argument("--runs-dir", default=None)
    ap.add_argument("--experiment", default="bench_v2_clean")
    ap.add_argument("--variants", nargs="+", default=["main", "rgb"])
    ap.add_argument("--archs", nargs="+", default=["resnet18", "resnet50", "convnext_tiny"])
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--block-deg", type=float, default=5.0)
    ap.add_argument("--out", default="compact_eval/predictions_compact.csv")
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N images (smoke test)")
    ap.add_argument("--keep-defective", action="store_true",
                    help="keep frames the defect screen flagged (default: drop them, as in the main benchmark)")
    args = ap.parse_args()

    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg = B.load_config(args.config, [])
    recs = B.load_bench_records(cfg)
    if not args.keep_defective:
        n0 = len(recs)
        recs = [r for r in recs if r["qc_verdict"] in ("ok", "unknown")]
        print(f"defect screen: kept {len(recs)} of {n0} frames "
              f"({n0 - len(recs)} flagged defective dropped; run qc_halpha_images.py first so frames are judged)")
    if args.limit:
        recs = recs[: args.limit]
    if not recs:
        sys.exit("no compact records loaded; check paths.folders in the config")
    for r in recs:
        r["block"] = block_id(r, args.block_deg)

    tcfg = B.load_config(args.train_config, [])
    runs_dir = Path(args.runs_dir or tcfg["paths"]["runs_dir"])
    train_recs = {r["file"]: r for r in B.load_bench_records(tcfg, verbose=False)}
    sp = json.load(open(tcfg["paths"]["bench_splits"]))
    excl = set(sp.get("exclude", []))
    train_blocks = []
    for k in range(args.folds):
        files = [f for f in sp["cv"][k]["train"] if f in train_recs and f not in excl]
        train_blocks.append({block_id(train_recs[f], args.block_deg) for f in files})
        print(f"fold {k}: {len(files)} training images in {len(train_blocks[-1])} sky blocks")
    elig = np.array([[r["block"] not in train_blocks[k] for k in range(args.folds)] for r in recs])
    print(f"compact images: {len(recs)}; scored by at least one never-seen fold: {int(elig.any(1).sum())}; "
          f"by all four: {int(elig.all(1).sum())}")

    rows = []
    for variant in args.variants:
        for arch in args.archs:
            ps = np.full((len(recs), args.folds), np.nan)
            for k in range(args.folds):
                ck = runs_dir / args.experiment / f"{variant}__{arch}" / "cv" / f"fold{k}" / "best.pt"
                if not ck.exists():
                    print(f"  missing {ck}, skipped")
                    continue
                model, ck_cfg, classes = T.load_checkpoint(ck, dev)
                out = T.predict(model, recs, ck_cfg, dev, classes, tta=ck_cfg["eval"].get("tta", True))
                ps[:, k] = out[0]
                print(f"  {variant}__{arch} fold{k}: scored {len(recs)} images")
                del model
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            if np.isnan(ps).all():
                continue
            e = elig & np.isfinite(ps)
            p_all = np.nanmean(ps, axis=1)
            with np.errstate(invalid="ignore"):
                p_un = np.where(e.any(1), np.nansum(np.where(e, ps, 0.0), 1) / np.maximum(e.sum(1), 1), np.nan)
            for i, r in enumerate(recs):
                row = dict(variant=variant, arch=arch, file=r["file"], name=r["name"], group=r["group"], kind=r["kind"],
                           subtype=r["subtype"], y=r["y"], ra=r["ra"], dec=r["dec"], l=r["l"], b=r["b"],
                           block=r["block"], survey=r["survey"], obj_arcsec=r["obj_arcsec"],
                           diam_source=r.get("diam_source"), snr=r.get("snr"),
                           p_all=p_all[i], p_unseen=p_un[i], n_unseen=int(e[i].sum()))
                for k in range(args.folds):
                    row[f"p_fold{k}"] = ps[i, k]
                    row[f"elig{k}"] = int(elig[i, k])
                rows.append(row)
    if not rows:
        sys.exit("no checkpoint found; check --runs-dir and --experiment")
    B.write_csv(args.out, rows)
    print(f"wrote {args.out}: {len(rows)} rows")


if __name__ == "__main__":
    main()
