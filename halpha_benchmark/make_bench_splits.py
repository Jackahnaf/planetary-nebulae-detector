#!/usr/bin/env python3
"""
Benchmark splits + leakage audit. Writes splits_bench.json (and audit CSVs) next to the config.

What it does
------------
1. Starts from the detector's splits (paths.splits = splits_ha.json: locked test set + 4 cross-validation folds,
   stratified by class/subtype, grouped by 5-degree sky blocks), so the classifiers are scored on exactly the same
   held-out images as the Faster R-CNN. If that file does not exist it builds new splits the same way
   (StratifiedGroupKFold), with the duplicate clusters below as extra grouping.
2. Finds RELATED observations that must never straddle train and test, and merges them into clusters:
     * same object name (both crops of one object);
     * catalogue duplicates: two entries closer than max(10", half the larger diameter, capped at 120")
       (e.g. an object listed as a true PN and as a HASH-rejected / SIMBAD mimic);
     * overlapping frames: two frames sharing more than --overlap of the smaller frame's sky area;
     * near-identical pixels: difference-hash of the H-alpha SURROUNDINGS (object blanked, 4x the box) within
       --hash-bits AND a thumbnail correlation above 0.95 (catches the same field fetched under two names).
3. Audits the splits: a cluster that appears in more than one held-out partition (test, fold0..3) is excluded
   everywhere; so is a cluster that holds both a PN and a mimic (contradictory labels). Both are written to
   audit_*.csv for you to look at.
4. Adds the extra evaluation designs (all built from the dev part only, so the locked test set stays untouched):
     * survey_to_iphas / survey_to_vphas: train on one survey (VPHAS+ south / IPHAS north), test on the other,
       objects in the overlap zone (l = 25-45 deg) removed, so train and test are separated on the sky AND in
       survey/instrument (external test);
     * random_leaky: plain image-level 4-fold split that ignores objects and sky (the "what if we had not grouped"
       control; the gap to the grouped CV measures duplicate / neighbour leakage).

    python make_bench_splits.py --config config_bench.yaml
"""
import argparse
import json
import math
import os
from collections import Counter, defaultdict

import numpy as np

import bench_common as B
from pndet_common import frame_overlap_deg2


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def block_id(rec, block_deg):
    l, b = B.radec_to_lb(rec["ra"], rec["dec"])
    return f"{int(l // block_deg)}_{int((b + 90.0) // block_deg)}"


def sep_arcsec(ra1, dec1, ra2, dec2):
    ra1, dec1, ra2, dec2 = map(np.radians, (ra1, dec1, ra2, dec2))
    s = np.sin((dec2 - dec1) / 2) ** 2 + np.cos(dec1) * np.cos(dec2) * np.sin((ra2 - ra1) / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(s, 0, 1)))) * 3600


def find_clusters(recs, args, cfg):
    n = len(recs)
    uf = UF(n)
    reasons = defaultdict(list)
    by_group = defaultdict(list)
    for i, r in enumerate(recs):
        by_group[r["group"]].append(i)
    for idx in by_group.values():
        for j in idx[1:]:
            uf.union(idx[0], j)

    # one entry per object for the catalogue match
    objs = [idx[0] for idx in by_group.values()]
    ra = np.array([recs[i]["ra"] for i in objs])
    dec = np.array([recs[i]["dec"] for i in objs])
    diam = np.array([recs[i]["diam"] or 0.0 for i in objs])
    cat_pairs = []
    for a in range(len(objs)):
        near = np.where(np.abs(dec[a + 1:] - dec[a]) < 0.05)[0] + a + 1
        if not len(near):
            continue
        s = sep_arcsec(ra[a], dec[a], ra[near], dec[near])
        lim = np.minimum(np.maximum(10.0, 0.5 * np.maximum(diam[a], diam[near])), 120.0)
        for k in near[s < lim]:
            i, j = objs[a], objs[k]
            uf.union(i, j)
            cat_pairs.append((i, j, float(sep_arcsec(ra[a], dec[a], ra[k], dec[k]))))
            reasons[(i, j)].append("catalogue position")

    # overlapping frames
    cra = np.array([r["cra"] for r in recs])
    cdec = np.array([r["cdec"] for r in recs])
    fov = np.array([r["fov"] for r in recs])
    n_ov = 0
    for i in range(n):
        near = np.where(np.abs(cdec[i + 1:] - cdec[i]) < (fov[i] + fov[i + 1:]) / 7200.0)[0] + i + 1
        for j in near:
            if recs[i]["group"] == recs[j]["group"]:
                continue
            a = dict(cra=cra[i], cdec=cdec[i], fov=fov[i])
            b = dict(cra=cra[j], cdec=cdec[j], fov=fov[j])
            ov = frame_overlap_deg2(a, b) / (min(fov[i], fov[j]) / 3600.0) ** 2
            if ov > args.overlap:
                uf.union(i, j)
                n_ov += 1

    # pixel near-duplicates
    hash_pairs = []
    if not args.no_hash:
        print("hashing H-alpha object crops ...")
        # The SURROUNDING sky is compared, with the object itself blanked: two point-like mimics look alike, but
        # only the same pointing has the same field stars around it.
        dcfg = dict(cfg["data"], channel="halpha", crop="box", crop_context=4.0, crop_min_px=160, input_size=64,
                    mask="none", stretch="none")
        c2 = dict(cfg, data=dcfg)
        hashes, thumbs = [], []
        for k, r in enumerate(recs):
            c, meta = B.prepare(r, c2, return_meta=True)
            om = B.object_mask(c.shape, meta["box_c"], 0.15)
            c = c.copy()
            c[om] = np.median(c[~om]) if (~om).any() else 0.0
            hashes.append(B.dhash(c))
            t = np.asarray(c[::2, ::2], np.float64).ravel()
            thumbs.append((t - t.mean()) / (t.std() + 1e-9))
            if (k + 1) % 1000 == 0:
                print(f"  {k + 1}/{len(recs)}")
        H = np.unpackbits(np.stack(hashes), axis=1).astype(np.int16)
        for i in range(n):
            d = np.abs(H[i + 1:] - H[i]).sum(1)
            for j in np.where(d <= args.hash_bits)[0] + i + 1:
                if recs[i]["group"] == recs[j]["group"]:
                    continue
                corr = float(np.mean(thumbs[i] * thumbs[j]))
                if corr > 0.95:
                    uf.union(i, j)
                    hash_pairs.append((i, j, int(np.abs(H[i] - H[j]).sum()), corr))
    clusters = [uf.find(i) for i in range(n)]
    print(f"related observations: {len(cat_pairs)} catalogue-position pairs, {n_ov} overlapping-frame pairs, "
          f"{len(hash_pairs)} pixel near-duplicate pairs")
    return clusters, cat_pairs, hash_pairs


def rebuild_detector_like(recs, clusters, cfg, seed):
    from sklearn.model_selection import StratifiedGroupKFold
    block = cfg.get("splits", {}).get("block_deg", 5.0)
    uf = UF(len(recs))
    first = {}
    for i, r in enumerate(recs):
        for key in (("b", block_id(r, block)), ("c", clusters[i])):
            if key in first:
                uf.union(first[key], i)
            else:
                first[key] = i
    groups = np.array([uf.find(i) for i in range(len(recs))])
    strata = np.array([f"{r['kind']}:{r['subtype']}" for r in recs])
    idx = np.arange(len(recs))
    sg = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
    dev, test = next(iter(sg.split(idx, strata, groups)))
    cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed + 1)
    folds = [{"train": [recs[dev[i]]["file"] for i in tr], "val": [recs[dev[i]]["file"] for i in va]}
             for tr, va in cv.split(dev, strata[dev], groups[dev])]
    return dict(test=[recs[i]["file"] for i in test], dev=[recs[i]["file"] for i in dev], folds=folds)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config_bench.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--overlap", type=float, default=0.25, help="frame overlap fraction that makes two frames related")
    ap.add_argument("--hash-bits", type=int, default=4, help="max differing bits (of 64) for a pixel near-duplicate")
    ap.add_argument("--no-hash", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = B.load_config(args.config, args.set)
    out = cfg["paths"]["bench_splits"]
    if os.path.exists(out) and not args.force:
        raise SystemExit(f"{out} exists; use --force to rebuild it (earlier benchmark results become invalid)")
    recs = B.load_bench_records(cfg)
    files = [r["file"] for r in recs]
    by = {r["file"]: i for i, r in enumerate(recs)}
    clusters, cat_pairs, hash_pairs = find_clusters(recs, args, cfg)
    cl_of = {r["file"]: clusters[i] for i, r in enumerate(recs)}

    sp = cfg["paths"]["splits"]
    if os.path.exists(sp):
        det = json.load(open(sp))
        source = sp
        print(f"using the detector's splits from {sp}")
    else:
        print(f"{sp} not found: building new grouped + stratified splits (the detector comparison then needs "
              f"the detector re-run on splits_bench.json)")
        det = rebuild_detector_like(recs, clusters, cfg, cfg["seed"])
        source = "rebuilt"
    part = {}
    for f in det["test"]:
        part[f] = "test"
    for k, fd in enumerate(det["folds"]):
        for f in fd["val"]:
            part[f] = f"fold{k}"
    missing = [f for f in files if f not in part]
    if missing:
        print(f"NOTE: {len(missing)} images are not in {sp} (new frames?); they are left out of every split")

    # audit
    members = defaultdict(list)
    for f in files:
        members[cl_of[f]].append(f)
    exclude, reason = set(), {}
    rows = []
    for c, fs in members.items():
        parts = {part.get(f, "none") for f in fs}
        kinds = {recs[by[f]]["kind"] for f in fs}
        names = sorted({recs[by[f]]["name"] for f in fs})
        why = []
        if len(parts - {"none"}) > 1:
            why.append("straddles " + "/".join(sorted(parts)))
        if len(kinds) > 1:
            why.append("PN and mimic labels in one cluster")
        if why:
            for f in fs:
                exclude.add(f)
                reason[f] = "; ".join(why)
            rows.append(dict(cluster=c, n_images=len(fs), names=" | ".join(names), kinds="/".join(sorted(kinds)),
                             partitions="/".join(sorted(parts)), reason="; ".join(why)))
    if rows:
        B.write_csv("audit_excluded_clusters.csv", rows)
    pr = [dict(a=recs[i]["name"], kind_a=recs[i]["kind"], b=recs[j]["name"], kind_b=recs[j]["kind"], sep_arcsec=s)
          for i, j, s in cat_pairs]
    if pr:
        B.write_csv("audit_catalogue_duplicates.csv", pr)
    hp = [dict(a=recs[i]["file"], b=recs[j]["file"], hash_bits=h, corr=c) for i, j, h, c in hash_pairs]
    if hp:
        B.write_csv("audit_pixel_duplicates.csv", hp)
    print(f"audit: {len(rows)} clusters ({len(exclude)} images) excluded from every split; "
          f"see audit_excluded_clusters.csv" if rows else "audit: no related observations straddle the splits")

    keep = lambda fs: [f for f in fs if f in by and f not in exclude]
    cv = [{"train": keep(fd["train"]), "val": keep(fd["val"])} for fd in det["folds"]]
    dev = keep(det["dev"])
    test = keep(det["test"])

    # survey hold-out (dev only), cluster-consistent, overlap zone removed
    lo, hi = B.SURVEY_OVERLAP_L
    sv = defaultdict(list)
    for f in dev:
        r = recs[by[f]]
        l, _ = B.radec_to_lb(r["ra"], r["dec"])
        if r["survey"] in ("iphas", "vphas") and not (lo <= l <= hi):
            sv[cl_of[f]].append((f, r["survey"]))
    iph, vph = [], []
    for c, lst in sv.items():
        s = {x[1] for x in lst}
        if len(s) == 1:
            (iph if "iphas" in s else vph).extend(x[0] for x in lst)
    surveys = {"survey_to_iphas": [{"train": vph, "val": iph}], "survey_to_vphas": [{"train": iph, "val": vph}]}

    rng = np.random.default_rng(cfg["seed"])
    perm = rng.permutation(len(dev))
    leaky = []
    for k in range(4):
        va = set(perm[k::4].tolist())
        leaky.append({"train": [dev[i] for i in range(len(dev)) if i not in va], "val": [dev[i] for i in sorted(va)]})

    res = dict(source=source, seed=cfg["seed"], cv=cv, dev=dev, test=test, random_leaky=leaky, **surveys,
               exclude=sorted(exclude), exclude_reason=reason, cluster={f: int(cl_of[f]) for f in files})
    json.dump(res, open(out, "w"))

    # description
    def desc(name, fs):
        rs = [recs[by[f]] for f in fs]
        c = Counter(r["label_sub"] for r in rs)
        s = Counter(r["survey"] for r in rs)
        q = Counter(r["qc_verdict"] for r in rs)
        print(f"{name:22s} {len(rs):6d}  " + " ".join(f"{k}={v}" for k, v in sorted(c.items()))
              + f" | survey {dict(s)} | qc {dict(q)}")
    print()
    desc("test (locked)", test)
    for k, fd in enumerate(cv):
        desc(f"cv fold{k} val", fd["val"])
    for k, v in surveys.items():
        desc(f"{k} train", v[0]["train"])
        desc(f"{k} val", v[0]["val"])
    # leakage assertions on the grouped designs
    for name, folds in [("cv", cv)] + list(surveys.items()):
        for fd in folds:
            a = {cl_of[f] for f in fd["train"]}
            b = {cl_of[f] for f in fd["val"]}
            assert not a & b, f"{name}: a related-observation cluster is in train and val"
    assert not {cl_of[f] for f in test} & {cl_of[f] for f in dev}, "test and dev share a cluster"
    lk = leaky[0]
    shared = len({recs[by[f]]['group'] for f in lk['train']} & {recs[by[f]]['group'] for f in lk['val']})
    print(f"\nleakage checks passed for cv / survey / test. random_leaky fold0 shares {shared} objects between "
          f"train and val (on purpose). Wrote {out}")


if __name__ == "__main__":
    main()
