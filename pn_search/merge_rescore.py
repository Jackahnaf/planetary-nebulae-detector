#!/usr/bin/env python3
"""
STEP 2c (GPU, one job): merge the independent scans into sky candidates, score every candidate with EVERY model on the
exact training-style crop, and apply the consensus scheme.

    python pn_search/merge_rescore.py --config pn_search/config_search.yaml [--manifest negatives]

1. Proposals of all models are grouped on the sky: two proposals are one candidate if their centres are within
   max(merge.link_arcsec, half the larger size) and their sizes differ by less than 2.5x (so a compact knot inside a
   large HII region stays separate from the region).
2. Each candidate gets one tile: the clean tile whose pixel scale puts the object closest to ~60 px and where it sits
   furthest from the edge. All CNNs score the same crop of that tile (side = 2.5 x box, >= 64 px, 8-view TTA): the
   number they would have given it on the test set. The detector's score is its best PN box in the candidate
   (0 if it found nothing above the scan floor), like its per-object test score.
3. Family score = mean of its members. flag_<family> = family score >= its locked-test threshold (thresholds.json).
   found_<family> = a member's OWN scan proposed it with a score within merge.proposal_slack (0.1) of that member's
   own test threshold (weaker proposals are dropped before merging).
   tier = number of families that found it on their own AND flag it (Ahnaf's scheme: independent scans that overlap).
   n_flag = number of families whose score is above threshold, whoever proposed it.
   combined = mean over families of -log10(fraction of test mimics scoring at least this high).
Output: search_runs/<run>/<field|negatives>/candidates_all.csv, sorted by tier then combined score (tier >= 1 or
n_flag >= 1 only). These are CANDIDATES, not planetary nebulae.
"""
import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import search_common as S  # noqa: E402

SIZE_RATIO = 2.5
TARGET_BOX_PX = 60.0


def cluster(props, link_arcsec, dec0):
    """Greedy sky clustering, highest score first. Returns list of clusters (lists of proposal dicts)."""
    order = sorted(props, key=lambda p: -p["score"])
    cell = 0.05                                                 # deg
    cosd = math.cos(math.radians(dec0))
    grid = defaultdict(list)
    clusters = []
    for p in order:
        gx, gy = int(p["ra"] * cosd / cell), int(p["dec"] / cell)
        best, bestd = None, None
        reach = max(link_arcsec, 0.5 * p["size_arcsec"] * SIZE_RATIO)
        k = int(math.ceil(reach / 3600.0 / cell)) + 1
        for dx in range(-k, k + 1):
            for dy in range(-k, k + 1):
                for ci in grid.get((gx + dx, gy + dy), ()):
                    c = clusters[ci][0]
                    big, small = max(c["size_arcsec"], p["size_arcsec"]), min(c["size_arcsec"], p["size_arcsec"])
                    if big > SIZE_RATIO * max(small, 1e-6):
                        continue
                    d = float(S.sep_arcsec(c["ra"], c["dec"], p["ra"], p["dec"]))
                    if d <= max(link_arcsec, 0.5 * big) and (bestd is None or d < bestd):
                        best, bestd = ci, d
        if best is None:
            clusters.append([p])
            grid[(gx, gy)].append(len(clusters) - 1)
        else:
            clusters[best].append(p)
    return clusters


def dedupe(ranked, link_arcsec):
    """The same object found at two scales (sizes > 2.5x apart) gives two candidates. Keep the better-ranked one when
    the other's centre lies within max(link, half the SMALLER size); count what was folded in."""
    kept, n = [], len(ranked)
    V = np.zeros((max(n, 1), 3))
    SZ = np.zeros(max(n, 1))
    for c in ranked:
        v = S.unit_vec(c["ra"], c["dec"])
        if kept:
            k = len(kept)
            d = np.degrees(2 * np.arcsin(np.clip(np.linalg.norm(V[:k] - v, axis=1) / 2, 0, 1))) * 3600.0
            lim = np.maximum(link_arcsec, 0.5 * np.minimum(SZ[:k], c["size_arcsec"]))
            hit = np.nonzero(d <= lim)[0]
            if len(hit):
                dup = kept[int(hit[0])]
                dup["n_duplicates"] += 1
                dup["duplicate_sizes"] = (dup["duplicate_sizes"] + f" {c['size_arcsec']:.0f}").strip()
                continue
        c["n_duplicates"], c["duplicate_sizes"] = 0, ""
        V[len(kept)], SZ[len(kept)] = v, c["size_arcsec"]
        kept.append(c)
    return kept


def pick_tile(idx_by_scale, ra, dec, size_arcsec):
    """(tile, x, y) for the best clean tile, or None."""
    best, key = None, None
    for name, idx in idx_by_scale.items():
        hits = idx.containing(ra, dec, margin_px=4)
        for i, x, y in hits:
            t = idx.tiles[i]
            box = size_arcsec / t["scale"]
            k = (abs(math.log(max(box, 1e-3) / TARGET_BOX_PX)) > 1.0, abs(math.log(max(box, 1e-3) / TARGET_BOX_PX)),
                 -min(x, y, t["size"] - x, t["size"] - y))
            # first: box within a factor e of the target; then closest to target scale; then most central
            k = (k[0], round(k[1], 1), k[2])
            if key is None or k < key:
                best, key = (t, x, y, box), k
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="pn_search/config_search.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--manifest", default="tiles", choices=["tiles", "negatives"])
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    cfg = S.load_config(args.config, args.set)
    import scan_models as SM
    import search_torch as ST
    rdir = S.run_dir(cfg)
    mpath, odir = SM.manifest_paths(cfg, args.manifest)
    tiles = S.load_manifest(mpath)
    thr = S.load_thresholds(cfg)
    fams = cfg["models"]["families"]
    models = S.all_models(cfg)
    fam_of = S.family_of(cfg)
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    props = []
    for m in models:
        p = odir / "proposals" / f"{m}.csv"
        if not p.exists():
            sys.exit(f"{p} missing: run scan_models.py for every model first")
        floor = thr["models"][m]["threshold"] - float(cfg["merge"].get("proposal_slack", 0.1))
        n0 = 0
        for r in S.read_csv(p):
            n0 += 1
            r["score"] = float(r["score"])
            if r["score"] < floor:
                continue
            for k in ("x", "y", "box_px", "ra", "dec", "size_arcsec"):
                r[k] = float(r[k])
            props.append(r)
        print(f"  {m}: {n0} proposals, {sum(p['model'] == m for p in props)} within {cfg['merge'].get('proposal_slack', 0.1)}"
              f" of its own test threshold ({thr['models'][m]['threshold']:.3f})")
    print(f"{len(props)} proposals from {len(models)} models kept")
    dec0 = float(np.median([t["dec_c"] for t in tiles]))
    cl = cluster(props, cfg["merge"]["link_arcsec"], dec0)
    print(f"{len(cl)} sky candidates after merging")

    by_scale = defaultdict(list)
    for t in tiles:
        by_scale[t["scale_name"]].append(t)
    idx_by_scale = {k: S.TileIndex(v) for k, v in by_scale.items()}
    cands = []
    for members in cl:
        top = members[0]
        l, b = S.radec_to_lb(top["ra"], top["dec"])
        if args.manifest == "tiles" and not S.in_field(cfg, l, b):
            continue
        tp = pick_tile(idx_by_scale, top["ra"], top["dec"], top["size_arcsec"])
        if tp is None:
            continue
        t, x, y, box = tp
        c = dict(ra=top["ra"], dec=top["dec"], l=l, b=b, size_arcsec=top["size_arcsec"], best_tile=t["tile"],
                 tile_scale_name=t["scale_name"], tile_fov_arcsec=t["fov_arcsec"], x=x, y=y, box_px=box,
                 tile_path=SM.tile_path(rdir, t), n_proposals=len(members))
        for f in fams:
            c[f"found_{f}"] = int(any(fam_of[p["model"]] == f for p in members))
        dets = [p["score"] for p in members if p["model"] == "detector"]
        c["score_detector"] = max(dets) if dets else 0.0
        cands.append(c)
    print(f"{len(cands)} candidates with a clean tile" + (" inside the field" if args.manifest == "tiles" else ""))

    cache = ST.TileCache(512)
    items = [(c["tile_path"], c["x"], c["y"], c["box_px"]) for c in cands]
    for m in models:
        if m == "detector":
            continue
        ck = Path(cfg["models"]["bench_runs"]) / m / "test" / "fold0" / "best.pt"
        mm = ST.load_cnn(ck, dev)
        s = ST.exact_scores(mm, items, cache, dev, tta=cfg["merge"].get("tta", True))
        for c, v in zip(cands, s):
            c[f"score_{m}"] = float(v)
        print(f"  rescored {len(items)} candidates with {m}", flush=True)
        del mm
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    keep = []
    for c in cands:
        fs = {}
        for f, ms in fams.items():
            fs[f] = float(np.mean([c[f"score_{m}"] for m in ms]))
            c[f"famscore_{f}"] = fs[f]
            c[f"flag_{f}"] = int(fs[f] >= thr["families"][f]["threshold"])
        c["n_flag"] = sum(c[f"flag_{f}"] for f in fams)
        c["tier"] = sum(c[f"flag_{f}"] and c[f"found_{f}"] for f in fams)
        c["found_by"] = "+".join(f for f in fams if c[f"found_{f}"])
        c["flagged_by"] = "+".join(f for f in fams if c[f"flag_{f}"])
        c["combined"] = S.combined_score(thr, fs)
        c["name"] = S.galactic_name(c["l"], c["b"])
        if c["n_flag"] >= 1:
            keep.append(c)
    keep.sort(key=lambda c: (-c["tier"], -c["combined"]))
    keep = dedupe(keep, cfg["merge"]["link_arcsec"])
    for i, c in enumerate(keep, 1):
        c["rank"] = i
    first = ["rank", "name", "ra", "dec", "l", "b", "size_arcsec", "tier", "n_flag", "combined", "found_by",
             "flagged_by"] + [f"famscore_{f}" for f in fams] + [f"flag_{f}" for f in fams] + \
            [f"found_{f}" for f in fams] + [f"score_{m}" for m in models] + \
            ["best_tile", "tile_scale_name", "tile_fov_arcsec", "x", "y", "box_px", "tile_path", "n_proposals", "n_duplicates", "duplicate_sizes"]
    out = odir / "candidates_all.csv"
    S.write_csv(out, keep, fields=first)
    nf = len(fams)
    print(f"wrote {out}: {len(keep)} candidates with at least one family above threshold")
    for t in range(nf, 0, -1):
        print(f"   tier {t} (found and flagged by {t} of {nf} families on their own): {sum(c['tier'] == t for c in keep)}")
    print(f"   tier 0 but flagged after rescoring: {sum(c['tier'] == 0 for c in keep)}")


if __name__ == "__main__":
    main()
