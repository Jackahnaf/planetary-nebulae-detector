#!/usr/bin/env python3
"""
Expected FALSE POSITIVES per field, measured on sky the models never saw.

The locked test set only has PNe and mimics, so it says how often a known mimic passes, not how many random patches of
Galactic-plane sky pass when every tile of a field is scanned. For that we use negative_dataset_ha: 1600 star-field
frames at |b| <= 5 deg placed away from every known PN and mimic. No v2 model was trained on them (the CNN benchmark
and the v2 detector used PN and mimic frames only); `manifest` checks this against the split files and refuses frames
that appear in any of them.

    python pn_search/calibrate_background.py manifest --config pn_search/config_search.yaml
    (then scan_models.py --manifest negatives for every model, and merge_rescore.py --manifest negatives)
    python pn_search/calibrate_background.py report --config pn_search/config_search.yaml

Each negative frame is assigned to the search scale with the nearest field of view (within a factor 1.6; others are
not used). `report` counts candidates per tier on those frames, divides by their sky area, and multiplies by the field
area for every scale (each scale covers the whole field once): expected false candidates per field, per tier, with
95% Poisson intervals -> search_runs/<run>/calibration.json + calibration.txt.
Caveats, also printed: (1) a negative frame may hold an unknown real PN, so the rate is a slight overestimate for
quiet sky; (2) the Cygnus field has far more bright HII emission than an average plane frame, so there it is an
UNDERestimate. crossmatch.py adds a field-internal check (how many KNOWN non-PN objects in the field were flagged).
"""
import argparse
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import search_common as S  # noqa: E402


def poisson_ci(k, conf=0.95):
    """Approximate (Wilson-Hilferty) two-sided Poisson interval for a count k."""
    z = 1.959964
    lo = 0.0 if k == 0 else k * (1 - 1 / (9 * k) - z / (3 * math.sqrt(k))) ** 3
    k1 = k + 1
    hi = k1 * (1 - 1 / (9 * k1) + z / (3 * math.sqrt(k1))) ** 3
    return lo, hi


def split_files(paths):
    """File names the models LEARNED from: every list under a 'train' or 'dev' key (test / val lists only score)."""
    used = set()

    def walk(x, learn):
        if isinstance(x, str):
            if learn:
                used.add(Path(x).name)
        elif isinstance(x, list):
            for v in x:
                walk(v, learn)
        elif isinstance(x, dict):
            for k, v in x.items():
                walk(v, learn or k in ("train", "dev"))
    for p in paths:
        if p and Path(p).exists():
            walk(json.load(open(p)), False)
    return used


def do_manifest(cfg, args):
    scales = cfg["tiles"]["scales"]
    used = split_files(args.splits)
    rows, skipped, trained = [], 0, 0
    for csvp in sorted(glob.glob(str(Path(args.negatives) / "annotations*.csv"))):
        for r in S.read_csv(csvp):
            fov, size = S.fnum(r.get("fov_arcsec")), S.fnum(r.get("img_size"))
            ra, dec = S.fnum(r.get("ra")), S.fnum(r.get("dec"))
            img = Path(args.negatives) / "images" / r["file"]
            if not all(np.isfinite([fov, size, ra, dec])) or not img.exists():
                skipped += 1
                continue
            if r["file"] in used:
                trained += 1
                continue
            ratio = [abs(math.log(fov / s["fov_arcsec"])) for s in scales]
            k = int(np.argmin(ratio))
            if ratio[k] > math.log(1.6):
                skipped += 1
                continue
            l, b = S.radec_to_lb(ra, dec)
            rows.append(dict(tile=Path(r["file"]).stem, scale_name=scales[k]["name"], fov_arcsec=fov, size=int(size),
                             ra_c=ra, dec_c=dec, l=l, b=b, file=str(img.resolve()), status="ok"))
    if trained:
        print(f"WARNING: {trained} negative frames appear in a training split (train/dev) and were left out")
    out = S.run_dir(cfg) / "negatives_manifest.csv"
    S.write_csv(out, rows)
    from collections import Counter
    c = Counter(r["scale_name"] for r in rows)
    a = {k: sum((r["fov_arcsec"] / 3600) ** 2 for r in rows if r["scale_name"] == k) for k in c}
    print(f"wrote {out}: {len(rows)} frames ({skipped} skipped: no image / no position / fov far from every scale)")
    for k in c:
        print(f"   {k:7s} {c[k]:5d} frames, {a[k]:.3f} deg2")
    if not args.splits or not any(Path(p).exists() for p in args.splits):
        print("NOTE: no split file found to check against; pass --splits so frames used in training are excluded")


def do_report(cfg):
    rdir = S.run_dir(cfg)
    man = S.load_manifest(rdir / "negatives_manifest.csv")
    cpath = rdir / "negatives" / "candidates_all.csv"
    if not cpath.exists():
        sys.exit(f"{cpath} missing: run scan_models.py and merge_rescore.py with --manifest negatives first")
    cands = S.read_csv(cpath)
    nf = len(cfg["models"]["families"])
    area_field = S.field_area_deg2(cfg)
    area = {}
    for t in man:
        area[t["scale_name"]] = area.get(t["scale_name"], 0.0) + (t["fov_arcsec"] / 3600.0) ** 2
    res = dict(field_area_deg2=area_field, scales={}, expected_per_field={})
    lines = [f"background false positives, measured on {len(man)} negative frames never used in training", ""]
    tot = {t: [0.0, 0.0, 0.0] for t in range(1, nf + 1)}
    tot["n_flag>=1"] = [0.0, 0.0, 0.0]
    for sc in cfg["tiles"]["scales"]:
        nm = sc["name"]
        A = area.get(nm, 0.0)
        cs = [c for c in cands if c["tile_scale_name"] == nm]
        res["scales"][nm] = dict(area_deg2=A, n_frames=sum(t["scale_name"] == nm for t in man))
        lines.append(f"{nm:7s} {res['scales'][nm]['n_frames']:5d} frames, {A:.3f} deg2"
                     + ("   (too little area for a useful rate)" if A < 0.05 else ""))
        if A <= 0:
            continue
        keys = [(t, sum(int(c["tier"]) >= t for c in cs)) for t in range(1, nf + 1)]
        keys.append(("n_flag>=1", len(cs)))
        for t, k in keys:
            lo, hi = poisson_ci(k)
            rate = (k / A, lo / A, hi / A)
            res["scales"][nm][f"tier>={t}" if t != "n_flag>=1" else t] = dict(count=k, per_deg2=rate[0],
                                                                                per_deg2_ci=[rate[1], rate[2]])
            for j in range(3):
                tot[t][j] += rate[j] * area_field
            lab = f"tier >= {t}" if t != "n_flag>=1" else "any family flags"
            lines.append(f"     {lab:17s} {k:5d} -> {rate[0]:8.2f} per deg2 [{rate[1]:.2f}, {rate[2]:.2f}]")
    lines += ["", f"expected FALSE candidates in the {area_field:.1f} deg2 field (all scales added):"]
    for t, v in tot.items():
        lab = f"tier >= {t}" if t != "n_flag>=1" else "any family flags"
        res["expected_per_field"][lab] = dict(mean=v[0], ci=[v[1], v[2]])
        lines.append(f"     {lab:17s} {v[0]:9.1f}   [{v[1]:.1f}, {v[2]:.1f}]")
    lines += ["", "Caveats: random plane sky is quieter than Cygnus X, so for this field these are lower limits; an",
              "unknown real PN in a negative frame would count as a false positive here. See crossmatch.py's",
              "known-mimic check for a field-internal estimate."]
    json.dump(res, open(rdir / "calibration.json", "w"), indent=1)
    (rdir / "calibration.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["manifest", "report"])
    ap.add_argument("--config", default="pn_search/config_search.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--negatives", default="negative_dataset_ha")
    ap.add_argument("--splits", nargs="*", default=["splits_ha_v2_clean.json", "splits_bench_v2.json"],
                    help="split files of the trained models; negatives listed in any of them are excluded")
    args = ap.parse_args()
    cfg = S.load_config(args.config, args.set)
    do_manifest(cfg, args) if args.mode == "manifest" else do_report(cfg)


if __name__ == "__main__":
    main()
