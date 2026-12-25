#!/usr/bin/env python3
"""
Evaluate trained models. The headline metric is FALSE PN CANDIDATES PER SQUARE DEGREE.

    python evaluate.py --split cv                    # pool all validation folds, choose + save the operating threshold
    python evaluate.py --split val  --fold 0         # one validation fold
    python evaluate.py --split train --fold 0        # (to list hard images for a second training pass)
    python evaluate.py --split test --final          # the locked test set: needs --final and a threshold fixed in advance

Outputs (in runs/<experiment>/<cv_eval|val_foldK|test_eval/<model>>):
    summary.txt, metrics.json, threshold sweeps, breakdowns by mimic type / survey / latitude / size,
    pr_curve.png, recall_vs_fp.png, confusion_matrix.png, false_pn_candidates.csv, hard_images.txt,
    examples/ (annotated images: false positives, missed PNe, correct detections), predictions.json

The operating threshold is chosen ONLY on pooled cross-validation validation data (--split cv) and saved to
runs/<experiment>/threshold.json. The test set is scored with that fixed threshold; every access is logged
in runs/<experiment>/test_access.log.
"""
import argparse
import csv
import datetime
import json
from pathlib import Path

import numpy as np

import pndet_metrics as M
import pndet_report as R
from pndet_common import load_config, load_records, set_seed


def to_jsonable(results, files=None):
    """One dict per image. 'file' (the image name) is stored too, so other code (the benchmark's per-object
    detector score) can match predictions by name instead of by position."""
    rows = [{k: np.asarray(v).tolist() for k, v in r.items()} for r in results]
    if files is not None:
        for row, f in zip(rows, files):
            row["file"] = f
    return rows


def from_jsonable(rows, files=None):
    if files is not None and rows and "file" in rows[0]:
        got = [r["file"] for r in rows]
        if got != list(files):
            raise SystemExit("saved predictions do not belong to these images (different split file?); "
                             "re-run without --reuse")
    out = []
    for r in rows:
        d = {k: np.asarray(v) for k, v in r.items() if k != "file"}
        for k in ("gt_boxes", "boxes"):
            d[k] = d[k].reshape(-1, 4).astype(float)
        for k in ("gt_labels", "labels"):
            d[k] = d[k].astype(int)
        d["scores"] = d["scores"].astype(float)
        out.append(d)
    return out


def infer(ckpt, recs, cfg, device, cache=None, reuse=False):
    if reuse and cache and Path(cache).exists():
        print(f"  reusing predictions from {cache}")
        return from_jsonable(json.load(open(cache)), [r["file"] for r in recs])
    import pndet_torch as T                    # imported here so metrics/reports work without torch
    device = device or T.get_device()
    model, _ = T.load_model_from_checkpoint(ckpt, cfg, device)
    res = T.predict(model, recs, cfg, device)
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        json.dump(to_jsonable(res, [r["file"] for r in recs]), open(cache, "w"))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--split", required=True, choices=["cv", "val", "train", "test"])
    ap.add_argument("--fold", default=None, help="fold number (for --split val / train)")
    ap.add_argument("--models", nargs="*", default=None, help="for --split test: e.g. fold0 fold1 full (default: all found)")
    ap.add_argument("--threshold", type=float, default=None, help="fixed operating threshold")
    ap.add_argument("--final", action="store_true", help="required to touch the locked test set")
    ap.add_argument("--reuse", action="store_true", help="reuse saved predictions.json instead of re-running the model")
    ap.add_argument("--no-viz", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    set_seed(cfg["seed"])
    records = load_records(cfg)
    by = {r["file"]: r for r in records}
    splits = json.load(open(cfg["paths"]["splits"]))
    listed = set(splits["test"]) | set(splits["dev"])
    missing = sorted(listed - set(by))
    if missing:
        raise SystemExit(f"{len(missing)} images in {cfg['paths']['splits']} are not in the dataset (e.g. {missing[:3]}). "
                         "Dropped frames? Use the splits file made for this dataset (make_det_splits_v2.py).")
    exp = Path(cfg["paths"]["runs_dir"]) / cfg["experiment"]
    device = None
    if not args.reuse:
        import pndet_torch as T
        device = T.get_device(args.device)
    nf = cfg["splits"]["n_folds"]

    # ------------------------------------------------------------ cross-validation pool
    if args.split == "cv":
        results, recs = [], []
        for k in range(nf):
            ck = exp / f"fold{k}" / "best.pt"
            if not ck.exists():
                raise SystemExit(f"missing {ck}: train fold {k} first")
            r = [by[x] for x in splits["folds"][k]["val"]]
            print(f"fold {k}: {len(r)} validation images")
            results += infer(ck, r, cfg, device, exp / "cv_eval" / f"predictions_fold{k}.json", args.reuse)
            recs += r
        out, flags, results = M.evaluate_all(results, recs, cfg, threshold=args.threshold)
        out_dir = exp / "cv_eval"
        txt, shown = R.write_reports(out_dir, out, results, recs, flags, cfg, "pooled cross-validation (validation folds)",
                                     viz=not args.no_viz)
        print(txt)
        if args.threshold is None:
            json.dump(dict(threshold=out["threshold"], mode=cfg["eval"]["threshold_mode"],
                           fp_budget_per_deg2=cfg["eval"]["fp_budget_per_deg2"],
                           chosen_on="pooled CV validation folds", n_images=len(recs)),
                      open(exp / "threshold.json", "w"), indent=1)
            print(f"operating threshold {out['threshold']:.2f} saved to {exp / 'threshold.json'}")
        print(f"reports in {out_dir}")
        return

    # ------------------------------------------------------------ one fold's train / val
    if args.split in ("val", "train"):
        if args.fold is None:
            raise SystemExit("--fold is required for --split val/train")
        f = splits["folds"][int(args.fold)]
        recs = [by[x] for x in f["val" if args.split == "val" else "train"]]
        ck = exp / f"fold{args.fold}" / "best.pt"
        out_dir = exp / f"{args.split}_fold{args.fold}"
        results = infer(ck, recs, cfg, device, out_dir / "predictions.json", args.reuse)
        out, flags, results = M.evaluate_all(results, recs, cfg, threshold=args.threshold)
        txt, _ = R.write_reports(out_dir, out, results, recs, flags, cfg, f"{args.split} fold {args.fold}", viz=not args.no_viz)
        print(txt)
        print(f"reports in {out_dir}")
        return

    # ------------------------------------------------------------ locked test set
    if not args.final:
        raise SystemExit("The test set is locked. Finish model selection first, then add --final.")
    thr = args.threshold
    if thr is None:
        tp = exp / "threshold.json"
        if not tp.exists():
            raise SystemExit("No threshold.json: run  python evaluate.py --split cv  first so the operating "
                             "point is chosen on validation data, not on the test set.")
        thr = json.load(open(tp))["threshold"]
    names = args.models or [n for n in [f"fold{k}" for k in range(nf)] + ["full"] if (exp / n / "best.pt").exists()]
    if not names:
        raise SystemExit("no trained models found")
    recs = [by[x] for x in splits["test"]]
    with open(exp / "test_access.log", "a") as f:
        f.write(f"{datetime.datetime.now().isoformat()}  models={names}  threshold={thr}  images={len(recs)}\n")
    rows = []
    for n in names:
        print(f"\n##### test set, model {n}, threshold {thr:.2f}")
        out_dir = exp / "test_eval" / n
        results = infer(exp / n / "best.pt", recs, cfg, device, out_dir / "predictions.json", args.reuse)
        out, flags, results = M.evaluate_all(results, recs, cfg, threshold=thr)
        txt, _ = R.write_reports(out_dir, out, results, recs, flags, cfg, f"TEST SET - model {n}", viz=not args.no_viz)
        print(txt)
        pn = out["at_threshold"]["all"]
        neg = out["at_threshold"].get("negatives", {})
        rows.append(dict(model=n, threshold=thr, recall=pn["recall"], precision=pn["precision"], f1=pn["f1"],
                         fp_per_deg2_negatives=neg.get("fp_per_deg2", float("nan")),
                         fp_per_deg2_all_standard=out["at_threshold"].get("all_standard_scale", {}).get("fp_per_deg2", float("nan")),
                         pn_ap=out["ap"][f"iou_{cfg['eval']['match_iou']}"]["pn"],
                         mimic_ap=out["ap"][f"iou_{cfg['eval']['match_iou']}"]["mimic"]))
    fold_rows = [r for r in rows if r["model"].startswith("fold")]
    if len(fold_rows) > 1:
        print("\nspread across the cross-validation models (same threshold, same test set):")
        for k in ("recall", "precision", "fp_per_deg2_negatives", "pn_ap"):
            v = np.array([r[k] for r in fold_rows], float)
            print(f"   {k:24s} mean {np.nanmean(v):.3f}  std {np.nanstd(v):.3f}")
    (exp / "test_eval").mkdir(parents=True, exist_ok=True)
    with open(exp / "test_eval" / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\nsummary: {exp / 'test_eval' / 'summary.csv'}")


if __name__ == "__main__":
    main()
