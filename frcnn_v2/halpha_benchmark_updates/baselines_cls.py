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
score among its detections that overlap the labelled box (IoU >= 0.1), 0 if it found nothing there (p_pn; also
p_mimic_det, p_pn_rel = pn / (pn + mimic), det_found). It only exists for the cv design (its own validation folds,
which must be the benchmark's folds: checked image by image) and for the test set once you have run it.
    python baselines_cls.py --config config_bench_v2.yaml --detector-only     # detector rows only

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


def _det_scores(r, p, iou_min=0.1):
    """Per-object scores from one frame's detections: best PN-class and best mimic-class score among detections
    that overlap the labelled box (IoU >= iou_min); 0 when the detector found nothing there."""
    gt = np.asarray(r["box"], float)
    boxes = np.asarray(p["boxes"], float).reshape(-1, 4)
    scores = np.asarray(p["scores"], float)
    labels = np.asarray(p["labels"], int)
    s_pn = s_mim = 0.0
    for b, s, lab in zip(boxes, scores, labels):
        ix = max(0, min(b[2], gt[2]) - max(b[0], gt[0])) * max(0, min(b[3], gt[3]) - max(b[1], gt[1]))
        iou = ix / ((b[2] - b[0]) * (b[3] - b[1]) + (gt[2] - gt[0]) * (gt[3] - gt[1]) - ix + 1e-9)
        if iou >= iou_min:
            if lab == 1:
                s_pn = max(s_pn, float(s))
            elif lab == 2:
                s_mim = max(s_mim, float(s))
    return s_pn, s_mim


def _load_det_preds(pj, names):
    """{file: prediction}. New evaluate.py files carry the image name; old ones are matched by position."""
    preds = json.load(open(pj))
    if preds and "file" in preds[0]:
        return {q["file"]: q for q in preds}
    if names is None or len(preds) != len(names):
        return None
    return dict(zip(names, preds))


def detector_rows(cfg, recs_by, sp):
    """Per-object PN score of the Faster R-CNN on its CV validation folds (and on the locked test set, if the
    detector's test evaluation exists). Every held-out benchmark image must get a detector score, otherwise
    nothing is written: a partial detector row would be scored on different images than the CNNs."""
    exp = Path(cfg["paths"].get("detector_experiment") or "")
    det_splits = cfg["paths"].get("detector_splits") or cfg["paths"]["splits"]
    label = cfg["paths"].get("detector_label", "frcnn")
    out_root = Path(cfg["paths"]["runs_dir"]) / cfg["experiment"] / f"detector__{label}"
    if not exp.exists() or not os.path.exists(det_splits):
        print(f"detector: {exp} or {det_splits} not found, skipped (detector comparison off)")
        return
    ds = json.load(open(det_splits))
    excl = set(sp.get("exclude", []))
    print(f"detector: {exp} with splits {det_splits}")
    import yaml
    for k in range(len(sp["cv"])):                  # the fold models must have been trained on these splits
        cu = exp / f"fold{k}" / "config_used.yaml"
        if cu.exists():
            used = (yaml.safe_load(open(cu)).get("paths") or {}).get("splits", "")
            if Path(used).name != Path(det_splits).name:
                raise SystemExit(f"detector: fold {k} was trained with splits '{used}', not '{det_splits}'")
        else:
            print(f"detector: WARNING {cu} not found; cannot confirm which splits fold {k} was trained on")

    def score(files_bench, pj, names, split, fold):
        if not pj.exists():
            raise SystemExit(f"detector: {pj} missing. Run the detector's evaluate.py --split cv first.")
        by_file = _load_det_preds(pj, names)
        if by_file is None:
            raise SystemExit(f"detector: {pj} cannot be matched to its images (old file without image names and a "
                             f"different number of images). Re-run the detector's evaluate.py.")
        missing = [f for f in files_bench if f not in by_file]
        if missing:
            raise SystemExit(f"detector: {len(missing)} of {len(files_bench)} held-out benchmark images of {split} "
                             f"fold {fold} have no detector prediction (e.g. {missing[:3]}): the detector was run on "
                             f"different folds. Check paths.detector_experiment / detector_splits.")
        rows = []
        for f in files_bench:
            r = recs_by[f]
            s_pn, s_mim = _det_scores(r, by_file[f])
            row = B.pred_row(r)
            row.update(p_pn=s_pn, p_mimic_det=s_mim, p_pn_rel=s_pn / (s_pn + s_mim) if s_pn + s_mim > 0 else 0.0,
                       det_found=int(max(s_pn, s_mim) > 0), split=split, fold=fold, variant="detector", arch=label,
                       channel="rgb", mask="none", train_filter="all", task="detector")
            rows.append(row)
        B.write_csv(out_root / split / f"fold{fold}" / "predictions.csv", rows)
        return len(rows)

    n_done = 0
    for k, bd in enumerate(sp["cv"]):
        files = [f for f in bd["val"] if f in recs_by and f not in excl]
        names = ds["folds"][k]["val"] if k < len(ds["folds"]) else None
        n_done += score(files, exp / "cv_eval" / f"predictions_fold{k}.json", names, "cv", k)
    print(f"detector: wrote per-object scores for {n_done} held-out CV images (all benchmark CV images covered)")
    pt = exp / "test_eval" / "full" / "predictions.json"
    if pt.exists():
        files = [f for f in sp["test"] if f in recs_by and f not in excl]
        n = score(files, pt, ds.get("test"), "test", 0)
        print(f"detector: wrote per-object scores for {n} locked-test images (final model)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config_bench.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--splits", nargs="*", default=["cv", "survey_to_iphas", "survey_to_vphas", "random_leaky"],
                    help="add 'test' (alone) for the locked test set")
    ap.add_argument("--detector-only", action="store_true",
                    help="only (re)write the detector's per-object scores; leave the GBM baselines as they are")
    args = ap.parse_args()
    cfg = B.load_config(args.config, args.set)
    from sklearn.ensemble import HistGradientBoostingClassifier
    recs = B.load_bench_records(cfg)
    by = {r["file"]: r for r in recs}
    sp = json.load(open(cfg["paths"]["bench_splits"]))
    excl = set(sp.get("exclude", []))
    if args.detector_only:
        detector_rows(cfg, by, sp)
        return
    print("computing features (cached in features.csv) ...")
    feats = build_features(recs, "features.csv")
    root = Path(cfg["paths"]["runs_dir"]) / cfg["experiment"]
    for split in args.splits:
        if split == "test":                        # locked test set: train on all dev, score the test frames, once
            with open(root / "test_access.log", "a") as f:
                import time
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} baselines (GBM)\n")
            folds = [{"train": sp["dev"], "val": sp["test"]}]
        else:
            folds = sp[split]
        for k, fd in enumerate(folds):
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
