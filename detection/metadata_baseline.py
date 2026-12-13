#!/usr/bin/env python3
"""
Shortcut check: how well can the CLASS be predicted WITHOUT looking at any nebula?

For every image it builds a few cheap features that say nothing about nebula shape:
survey (Legacy/DSS), field of view, |Galactic latitude|, overall brightness/contrast, and the fraction of
bright pixels (a star-density proxy). A gradient-boosted classifier is trained with the same grouped folds as
the detector and scored on the held-out folds.

    python metadata_baseline.py

Read the result as: AUC 0.5 = no shortcut; the closer to 1.0, the more a detector could cheat by learning
sky position / star density instead of nebula appearance. Compare the detector's PN-vs-mimic result with it.
"""
import argparse
import json

import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from pndet_common import load_config, load_records


def features(rec):
    with Image.open(rec["path"]) as im:
        a = np.asarray(im.convert("L"), dtype=np.float32)
    mu, sd = float(a.mean()), float(a.std())
    return [1.0 if rec["source"] == "legacy" else 0.0, np.log(rec["fov"]), abs(rec["b"]),
            mu, sd, float(np.mean(a > mu + 3 * sd)), float(np.mean(a > mu + 6 * sd))]


NAMES = ["is_legacy", "log_fov", "abs_b", "mean", "std", "frac>3sigma", "frac>6sigma"]


def oof_auc(X, y, folds, cols):
    pred = np.full(len(y), np.nan)
    for tr, va in folds:
        clf = HistGradientBoostingClassifier(max_iter=150, random_state=0)
        clf.fit(X[tr][:, cols], y[tr])
        pred[va] = clf.predict_proba(X[va][:, cols])[:, 1]
    ok = ~np.isnan(pred)
    return roc_auc_score(y[ok], pred[ok])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    records = load_records(cfg)
    splits = json.load(open(cfg["paths"]["splits"]))
    idx = {r["file"]: i for i, r in enumerate(records)}
    print("computing features ...")
    X = np.array([features(r) for r in records])
    kind = np.array([r["kind"] for r in records])
    folds = [(np.array([idx[x] for x in f["train"]]), np.array([idx[x] for x in f["val"]])) for f in splits["folds"]]

    tasks = {"PN vs mimic": (kind == "pn", np.isin(kind, ["pn", "mimic"])),
             "PN vs everything else": (kind == "pn", np.ones(len(kind), bool)),
             "background vs objects": (kind == "background", np.ones(len(kind), bool))}
    sets = {"all features": list(range(len(NAMES))), "|b| only": [2], "survey + fov only": [0, 1],
            "pixel statistics only": [3, 4, 5, 6]}
    print(f"\n{'task':26s}" + "".join(f"{k:>24s}" for k in sets))
    for tname, (y, use) in tasks.items():
        ii = np.where(use)[0]
        remap = {g: n for n, g in enumerate(ii)}
        f2 = [(np.array([remap[i] for i in tr if i in remap]), np.array([remap[i] for i in va if i in remap]))
              for tr, va in folds]
        row = [oof_auc(X[ii], y[ii].astype(int), f2, cols) for cols in sets.values()]
        print(f"{tname:26s}" + "".join(f"{v:24.3f}" for v in row))
    print("\nAUC (cross-validated, same grouped folds as the detector). 0.5 = cannot tell the classes apart.")


if __name__ == "__main__":
    main()
