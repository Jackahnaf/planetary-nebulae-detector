#!/usr/bin/env python3
"""
Tiny SYNTHETIC H-alpha dataset in the exact on-disk format of pn_dataset_ha / mimic_dataset_ha, for testing the
benchmark code without the real images (CPU, minutes). Nothing here is used for results.

    python make_synthetic_bench.py --out synth --n-pn 60 --n-mimic 60
    cd synth && python ../make_bench_splits.py --config config_bench.yaml && python ../train_cls.py --smoke ...

Objects: PNe = shells / rings (+ central star), some compact; H II regions = large clumpy diffuse emission;
symbiotic / post-AGB = point sources; SNRs = filament arcs; reflection nebulae = weak in H-alpha, bright in r/i.
A few frames get survey defects (black strip / saturated block) and a QC report that flags them.
"""
import argparse
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image

MIMICS = ["hii_region", "reflection_nebula", "supernova_remnant", "symbiotic_star", "post_agb_star", "hash_rejected"]


def lb_ok(ra, dec):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from pndet_common import radec_to_lb
    l, b = radec_to_lb(ra, dec)
    return abs(b) < 6, l, b


def star_field(rng, S, n):
    a = np.zeros((S, S), np.float32)
    yy, xx = np.mgrid[0:S, 0:S]
    for _ in range(n):
        x, y = rng.uniform(0, S, 2)
        f = rng.pareto(1.5) * 0.15 + 0.05
        s = rng.uniform(0.8, 1.6)
        r0 = int(5 * s) + 1
        xi, yi = int(x), int(y)
        y0, y1, x0, x1 = max(0, yi - r0), min(S, yi + r0 + 1), max(0, xi - r0), min(S, xi + r0 + 1)
        a[y0:y1, x0:x1] += f * np.exp(-((xx[y0:y1, x0:x1] - x) ** 2 + (yy[y0:y1, x0:x1] - y) ** 2) / (2 * s * s))
    return a


def obj_image(kind, rng, S, cx, cy, R):
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    q = rng.uniform(0.6, 1.0)
    th = rng.uniform(0, np.pi)
    dx, dy = xx - cx, yy - cy
    u = dx * np.cos(th) + dy * np.sin(th)
    v = (-dx * np.sin(th) + dy * np.cos(th)) / q
    r = np.hypot(u, v)
    ha = np.zeros((S, S), np.float32)
    br = np.zeros((S, S), np.float32)
    if kind == "pn":
        w = max(1.0, R * rng.uniform(0.12, 0.3))
        ha += 0.6 * np.exp(-((r - 0.75 * R) ** 2) / (2 * w * w)) + 0.15 * np.exp(-(r / (0.6 * R)) ** 2)
        if R < 8:
            ha += 0.7 * np.exp(-(r / max(R * 0.5, 1)) ** 2)
        if rng.random() < 0.7:
            br += 0.4 * np.exp(-(dx ** 2 + dy ** 2) / 2.0)
    elif kind == "hii_region":
        for _ in range(8):
            ox, oy = rng.normal(0, R * 0.5, 2)
            s = R * rng.uniform(0.3, 0.8)
            ha += rng.uniform(0.1, 0.35) * np.exp(-((dx - ox) ** 2 + (dy - oy) ** 2) / (2 * s * s))
        br += 0.3 * ha
    elif kind in ("symbiotic_star", "post_agb_star"):
        ha += 0.8 * np.exp(-(dx ** 2 + dy ** 2) / 3.0)
        br += 0.7 * np.exp(-(dx ** 2 + dy ** 2) / 3.0)
    elif kind == "supernova_remnant":
        for _ in range(3):
            a0 = rng.uniform(0, 2 * np.pi)
            ang = np.arctan2(dy, dx)
            arc = np.exp(-((r - R * rng.uniform(0.6, 1.0)) ** 2) / 4.0) * (np.cos(ang - a0) > 0.5)
            ha += 0.4 * arc
    elif kind == "reflection_nebula":
        br += 0.4 * np.exp(-(r / R) ** 2)
        ha += 0.08 * np.exp(-(r / R) ** 2)
    else:  # hash_rejected: faint ambiguous blob
        ha += 0.25 * np.exp(-(r / (0.7 * R)) ** 2)
        br += 0.1 * np.exp(-(r / (0.7 * R)) ** 2)
    return ha, br


def make(rng, kind, S=512, defect=None):
    R = float(np.clip(rng.lognormal(np.log(14), 0.7), 3, 70))
    side = 2.3 * R
    cx, cy = rng.uniform(side / 2 + 4, S - side / 2 - 4, 2)
    stars = star_field(rng, S, int(rng.uniform(150, 400)))
    ha_o, br_o = obj_image(kind, rng, S, cx, cy, R)
    sky = [0.08, 0.1, 0.12]
    bands = []
    for k, (o, sc) in enumerate([(ha_o, 0.6), (br_o, 1.0), (br_o, 1.1)]):
        b = sky[k] + sc * stars + o + rng.normal(0, 0.02, (S, S))
        bands.append(np.clip(b, 0, 1))
    img = np.stack(bands, -1)
    if defect == "nodata":
        img[:, :60] = 0
    elif defect == "clipped":
        img[:80, S - 80:, 2] = 1.0
    box = [cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2]
    return (img * 255).astype(np.uint8), box, R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synth")
    ap.add_argument("--n-pn", type=int, default=60)
    ap.add_argument("--n-mimic", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    root = Path(args.out)
    fov = 169.0
    S = 512
    det_rows, mim_rows = [], []
    for folder, n, kinds in (("pn_dataset_ha", args.n_pn, ["pn"]), ("mimic_dataset_ha", args.n_mimic, MIMICS)):
        d = root / folder
        (d / "images").mkdir(parents=True, exist_ok=True)
        rows, qc, logs = [], [], []
        for i in range(n):
            kind = kinds[i % len(kinds)]
            while True:
                ra, dec = rng.uniform(0, 360), rng.uniform(-60, 60)
                ok, l, b = lb_ok(ra, dec)
                if ok:
                    break
            name = f"{kind}_{i:04d}"
            if kind != "pn":
                mim_rows.append(dict(Name=name, DRAJ2000=ra, DDECJ2000=dec, MajDiam=0, mimic_type=kind,
                                     diam_source="catalog" if rng.random() < 0.7 else "sampled"))
            for c in range(2):
                defect = rng.choice([None] * 8 + ["nodata", "clipped"])
                img, box, R = make(rng, kind, S, defect)
                fn = f"{name}_{c}.jpg"
                Image.fromarray(img).save(d / "images" / fn, quality=92)
                diam = 2 * R / 1.15 * fov / S
                rows.append([fn, name, ra, dec, round(diam, 2), *[round(v, 1) for v in box], S, "halpha", fov,
                             0 if kind == "pn" else 1, kind])
                qc.append([fn, "defective" if defect else "ok", {"nodata": "nodata", "clipped": "clipped_patch"}.get(defect, "clean"),
                           0, 0, 0, 0, "", 0, 0, 0, 0, 0])
                logs.append([fn, name, "clean", "iphas" if l > 30 and dec > -5 else "vphas", 1, 0, 0, "", ""])
                det_rows.append([fn, "pn" if kind == "pn" else "mimic", kind, float(rng.uniform(1, 40)), 0])
        with open(d / "annotations.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file", "name", "ra", "dec", "diam_arcsec", "x0", "y0", "x1", "y1", "img_size", "source",
                        "fov_arcsec", "class", "subtype"])
            w.writerows(rows)
        with open(root / f"qc_report_{folder}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file", "verdict", "main_category", "pct_nodata", "pct_fill", "pct_clipped_patch", "n_seams",
                        "seam_bands", "n_lines", "touches_border", "touches_box", "legacy_flat_pct", "legacy_reject"])
            w.writerows(qc)
        with open(d / "fetch_log_shard0.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file", "name", "outcome", "survey", "frames", "shifts", "redraws", "defects_seen", "reason"])
            w.writerows(logs)
    with open(root / "detectability_ha.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "kind", "subtype", "snr", "contrast"])
        w.writerows(det_rows)
    with open(root / "mimic_catalog_ha.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(mim_rows[0].keys()))
        w.writeheader()
        w.writerows(mim_rows)
    here = Path(__file__).resolve().parent
    cfg = (here / "config_bench.yaml").read_text()
    (root / "config_bench.yaml").write_text(cfg)
    print(f"wrote synthetic dataset to {root}/ ({args.n_pn} PN objects, {args.n_mimic} mimic objects, 2 crops each)")


if __name__ == "__main__":
    main()
