#!/usr/bin/env python3
"""
Non-CNN baselines and the existing detector, scored on exactly the same held-out images as the CNNs.

    python baselines_cls.py                    # metadata / acquisition / size / morphology baselines + detector
    python baselines_cls.py --splits cv survey_to_iphas survey_to_vphas random_leaky

Feature sets (gradient-boosted trees, HistGradientBoostingClassifier, same folds):
    metadata      Galactic |b| and l, survey (IPHAS / VPHAS+), field of view, pixel scale
                  -> can the class be guessed from WHERE and HOW the frame was taken?
    acquisition   survey, QC verdict / defect category, and sky statistics measured OUTSIDE the object
                  (median, robust spread, star fraction > 3 / 6 sigma, in H-alpha and in r)
                  -> image-acquisition / survey-artifact shortcut
    size          log catalogue size of the box in arcsec only
    morphology    the hand-crafted H-alpha morphology indices of morphology.py (no position, no survey)
    meta+size     metadata + size (the strongest "no-pixels-of-the-nebula" baseline)
The detector (Faster R-CNN, paths.detector_experiment) is converted to a per-object score: the highest PN-class
score among its detections that overlap the labelled box (IoU >= 0.1), 0 if it found nothing there. It only exists
for the cv design (its own validation folds) and for the test set once you have run it.

Outputs: <runs_dir>/<experiment>/baseline_<set>__gbm/<split>/fold<k>/predictions.csv (+ detector__frcnn),
features.csv (all features per image, also used by analyze_bench.py).
"""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

import bench_common as B
import morphology as MO

META = ["abs_b", "l", "is_iphas", "log_fov", "pix_arcsec"]
ACQ = ["is_iphas", "qc_defective", "qc_cat_code", "sky_med_ha", "sky_sd_ha", "star3_ha", "star6_ha", "sky_med_r",
       "sky_sd_r", "star3_r"]
SIZE = ["log_obj_arcsec"]
SETS = {"metadata": META, "acquisition": ACQ, "size": SIZE, "morphology": MO.FEATURES, "meta+size": META + SIZE}
QC_CODES = {"clean": 0, "ok": 0, "seam": 1, "line": 2, "nodata": 3, "fill": 4, "clipped_patch": 5}


def image_features(rec):
    rgb = B.load_rgb_u8(rec["path"])
    m = ~B.object_mask(rgb.shape, rec["box"], 0.5)
    f = {}
    for name, ch in (("ha", 0), ("r", 1)):
        a = rgb[..., ch].astype(np.float32)
        med, sd = B.robust_sky(a, m)
        f[f"sky_med_{name}"] = med
        f[f"sky_sd_{name}"] = sd
        f[f"star3_{name}"] = float((a[m] > med + 3 * sd).mean())
        f[f"star6_{name}"] = float((a[m] > med + 6 * sd).mean())
    return f


def build_features(recs, cache):
    have = {}
    if os.path.exists(cache):
        have = {r["file"]: r for r in B.read_csv(cache)}
    rows = []
    for k, r in enumerate(recs):
        if r["file"] in have:
            rows.append(have[r["file"]])
            continue
        row = dict(file=r["file"], abs_b=abs(r["b"]), l=r["l"], is_iphas=int(r["survey"] == "iphas"),
                   log_fov=math.log(r["fov"]), pix_arcsec=r["pix_arcsec"],
                   qc_defective=int(r["qc_verdict"] == "defective"), qc_cat_code=QC_CODES.get(r["qc_category"], -1),
                   log_obj_arcsec=math.log(max(r["obj_arcsec"], 0.1)))
        row.update(image_features(r))
        try:
            row.update(MO.morph_features(r))
        except Exception as e:                       # never lose the row for one odd frame
            print(f"  morphology failed for {r['file']}: {e}")
        rows.append(row)
        if (k + 1) % 500 == 0:
            print(f"  features {k + 1}/{len(recs)}", flush=True)
    B.write_csv(cache, rows)
    return {r["file"]: r for r in B.read_csv(cache)}


def to_matrix(feats, files, cols):
    X = np.full((len(files), len(cols)), np.nan)
    for i, f in enumerate(files):
        for j, c in enumerate(cols):
            v = feats[f].get(c)
            try:
                X[i, j] = float(v)
            except (TypeError, ValueError):
                pass
    return X


def detector_rows(cfg, recs_by, sp):
    """Per-object PN score of the existing Faster R-CNN on its CV validation folds."""
    exp = Path(cfg["paths"].get("detector_experiment") or "")
    det_splits = cfg["paths"]["splits"]
    if not exp.exists() or not os.path.exists(det_splits):
        print(f"detector: {exp} or {det_splits} not found, skipped")
        return
    ds = json.load(open(det_splits))
    excl = set(sp.get("exclude", []))
    n_done = 0
    for k, fd in enumerate(ds["folds"]):
        pj = exp / "cv_eval" / f"predictions_fold{k}.json"
        if not pj.exists():
            print(f"detector: {pj} missing (run evaluate.py --split cv for the detector), skipped")
            return
        preds = json.load(open(pj))
        if len(preds) != len(fd["val"]):
            print(f"detector: {pj} has {len(preds)} entries but fold {k} has {len(fd['val'])} images; skipped")
            return
        rows = []
        for f, p in zip(fd["val"], preds):
            r = recs_by.get(f)
            if r is None or f in excl:
                continue
            gt = np.asarray(r["box"], float)
            boxes = np.asarray(p["boxes"], float).reshape(-1, 4)
            scores = np.asarray(p["scores"], float)
            labels = np.asarray(p["labels"], int)
            s_pn = s_mim = 0.0
            for b, s, lab in zip(boxes, scores, labels):
                ix = max(0, min(b[2], gt[2]) - max(b[0], gt[0])) * max(0, min(b[3], gt[3]) - max(b[1], gt[1]))
                iou = ix / ((b[2] - b[0]) * (b[3] - b[1]) + (gt[2] - gt[0]) * (gt[3] - gt[1]) - ix + 1e-9)
                if iou >= 0.1:
                    if lab == 1:
                        s_pn = max(s_pn, s)
                    elif lab == 2:
                        s_mim = max(s_mim, s)
            row = B.pred_row(r)
            row.update(p_pn=s_pn, p_mimic_det=s_mim, split="cv", fold=k, variant="detector", arch="frcnn",
                       channel="rgb", mask="none", train_filter="all", task="detector")
            rows.append(row)
        out = Path(cfg["paths"]["runs_dir"]) / cfg["experiment"] / "detector__frcnn" / "cv" / f"fold{k}"
        B.write_csv(out / "predictions.csv", rows)
        n_done += len(rows)
    print(f"detector: wrote per-object scores for {n_done} held-out images")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config_bench.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--splits", nargs="*", default=["cv", "survey_to_iphas", "survey_to_vphas", "random_leaky"])
    args = ap.parse_args()
    cfg = B.load_config(args.config, args.set)
    from sklearn.ensemble import HistGradientBoostingClassifier
    recs = B.load_bench_records(cfg)
    by = {r["file"]: r for r in recs}
    sp = json.load(open(cfg["paths"]["bench_splits"]))
    excl = set(sp.get("exclude", []))
    print("computing features (cached in features.csv) ...")
    feats = build_features(recs, "features.csv")
    root = Path(cfg["paths"]["runs_dir"]) / cfg["experiment"]
    for split in args.splits:
        for k, fd in enumerate(sp[split]):
            tr = [f for f in fd["train"] if f in by and f not in excl]
            va = [f for f in fd["val"] if f in by and f not in excl]
            ytr = np.array([by[f]["y"] for f in tr])
            yva = np.array([by[f]["y"] for f in va])
            line = []
            for name, cols in SETS.items():
                clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)
                clf.fit(to_matrix(feats, tr, cols), ytr)
                p = clf.predict_proba(to_matrix(feats, va, cols))[:, 1]
                rows = []
                for f, pi in zip(va, p):
                    row = B.pred_row(by[f])
                    row.update(p_pn=float(pi), split=split, fold=k, variant=f"baseline_{name}", arch="gbm",
                               channel="-", mask="none", train_filter="all", task="binary")
                    rows.append(row)
                B.write_csv(root / f"baseline_{name}__gbm" / split / f"fold{k}" / "predictions.csv", rows)
                line.append(f"{name} {B.auc(yva, p):.3f}")
            print(f"{split} fold{k}: AUC  " + "  ".join(line))
    detector_rows(cfg, by, sp)


if __name__ == "__main__":
    main()
