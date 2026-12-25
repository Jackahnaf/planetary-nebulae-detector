#!/usr/bin/env python3
"""
Create the locked test set and the cross-validation folds.

Leakage protection
------------------
* Splits are made on SKY BLOCKS (Galactic l,b cells, default 5 deg), not on images.
  Both crops of one object, neighbouring objects, and frames cut from the same plate
  region therefore always land in the same split.
* Each block is assigned whole, with stratification on class/subtype
  (scikit-learn StratifiedGroupKFold), so every split sees every kind of object.
* The script then asserts that no object and no sky block appears in two splits.

Output: splits.json
    "test"   : image names of the locked test set (do not look at it until the end)
    "folds"  : n_folds dicts {"train": [...], "val": [...]} built from the remaining data
    "dev"    : all non-test image names (used for the final model)

    python make_splits.py --config config.yaml
"""
import argparse
import json
from collections import Counter, defaultdict

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from pndet_common import group_areas, load_config, load_records, radec_to_lb


def block_id(rec, block_deg):
    """Sky block of the OBJECT (its catalogue position, shared by all its crops), so two crops of
    one object can never straddle a block edge. Background frames use their own centre."""
    l, b = radec_to_lb(rec["ra"], rec["dec"])
    return f"{int(l // block_deg)}_{int((b + 90.0) // block_deg)}"


def make_splits(records, cfg):
    seed = cfg["seed"]
    n_folds = cfg["splits"]["n_folds"]
    block = cfg["splits"]["block_deg"]
    n_test = max(2, round(1.0 / cfg["splits"]["test_fraction"]))

    groups = np.array([block_id(r, block) for r in records])
    strata = np.array([f"{r['kind']}:{r['subtype']}" for r in records])
    idx = np.arange(len(records))

    sgkf = StratifiedGroupKFold(n_splits=n_test, shuffle=True, random_state=seed)
    dev_idx, test_idx = next(iter(sgkf.split(idx, strata, groups)))

    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed + 1)
    folds = []
    for tr, va in cv.split(dev_idx, strata[dev_idx], groups[dev_idx]):
        folds.append({"train": [records[dev_idx[i]]["file"] for i in tr],
                      "val": [records[dev_idx[i]]["file"] for i in va]})

    splits = {"seed": seed, "block_deg": block,
              "test": [records[i]["file"] for i in test_idx],
              "dev": [records[i]["file"] for i in dev_idx],
              "folds": folds}
    check_no_leakage(records, splits, block)
    return splits


def check_no_leakage(records, splits, block):
    by_file = {r["file"]: r for r in records}
    parts = {"test": splits["test"]}
    for k, f in enumerate(splits["folds"]):
        parts[f"fold{k}_val"] = f["val"]
    # test vs dev
    assert not set(splits["test"]) & set(splits["dev"]), "test and dev share images"
    test_blocks = {block_id(by_file[f], block) for f in splits["test"]}
    dev_blocks = {block_id(by_file[f], block) for f in splits["dev"]}
    assert not test_blocks & dev_blocks, "a sky block is in both test and dev"
    test_groups = {by_file[f]["group"] for f in splits["test"]}
    dev_groups = {by_file[f]["group"] for f in splits["dev"]}
    assert not test_groups & dev_groups, "an object is in both test and dev"
    # within CV
    for k, f in enumerate(splits["folds"]):
        assert not set(f["train"]) & set(f["val"]), f"fold {k}: train/val share images"
        tb = {block_id(by_file[x], block) for x in f["train"]}
        vb = {block_id(by_file[x], block) for x in f["val"]}
        assert not tb & vb, f"fold {k}: a sky block is in both train and val"
        tg = {by_file[x]["group"] for x in f["train"]}
        vg = {by_file[x]["group"] for x in f["val"]}
        assert not tg & vg, f"fold {k}: an object is in both train and val"
        assert set(f["train"]) | set(f["val"]) == set(splits["dev"]), f"fold {k} does not cover dev"
    # each val fold distinct
    vals = [set(f["val"]) for f in splits["folds"]]
    for i in range(len(vals)):
        for j in range(i + 1, len(vals)):
            assert not vals[i] & vals[j], "validation folds overlap"


def describe(records, splits):
    by_file = {r["file"]: r for r in records}
    rows = [("test", splits["test"])]
    for k, f in enumerate(splits["folds"]):
        rows.append((f"fold{k}-val", f["val"]))
        rows.append((f"fold{k}-train", f["train"]))
    kinds = ["pn", "mimic", "background"]
    print(f"\n{'split':14s}{'images':>8s}" + "".join(f"{k:>12s}" for k in kinds) + f"{'area deg2':>12s}")
    for name, files in rows:
        rs = [by_file[x] for x in files]
        c = Counter(r["kind"] for r in rs)
        print(f"{name:14s}{len(rs):8d}" + "".join(f"{c.get(k, 0):12d}" for k in kinds)
              + f"{sum(group_areas(rs).values()):12.2f}")
    print("\nsubtypes in the locked test set:",
          dict(Counter(by_file[x]["subtype"] for x in splits["test"])))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--force", action="store_true", help="overwrite an existing splits file")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    out = cfg["paths"]["splits"]
    import os
    if os.path.exists(out) and not args.force:
        raise SystemExit(f"{out} already exists. The test set must stay fixed; use --force only if you are "
                         "sure you want to start over (all earlier results become invalid).")
    records = load_records(cfg)
    splits = make_splits(records, cfg)
    describe(records, splits)
    with open(out, "w") as f:
        json.dump(splits, f)
    print(f"\nLeakage checks passed. Wrote {out}")


if __name__ == "__main__":
    main()
