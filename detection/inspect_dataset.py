#!/usr/bin/env python3
"""
Inspect the PN / mimic / negative datasets BEFORE any model is trained.

It reads only what is on disk (images, YOLO labels, annotations*.csv) and reports:
  * images per class and per subtype, unique objects, crops per object
  * survey mix (Legacy colour vs DSS grey) per class, measured from the actual pixels
  * field-of-view (angular scale) and box-size distributions per class
  * Galactic latitude per class (a possible shortcut: sky position != nebula shape)
  * label / image consistency problems
  * warnings where a class differs from the others in a way a model could exploit

    python inspect_dataset.py                                  # pn_dataset mimic_dataset negative_dataset
    python inspect_dataset.py --folders combined_dataset negative_dataset
    python inspect_dataset.py --sample 500 --report dataset_report.json

Nothing is modified. Needs only numpy and Pillow.
"""
import argparse
import csv
import glob
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

CLASS_NAMES = {"0": "pn", "1": "mimic", "": "background"}

# J2000 equatorial -> Galactic
_RA_NGP, _DEC_NGP, _L_NCP = map(math.radians, (192.85948, 27.12825, 122.93192))


def radec_to_lb(ra_deg, dec_deg):
    ra, dec = math.radians(ra_deg), math.radians(dec_deg)
    sin_b = (math.sin(dec) * math.sin(_DEC_NGP)
             + math.cos(dec) * math.cos(_DEC_NGP) * math.cos(ra - _RA_NGP))
    b = math.asin(max(-1, min(1, sin_b)))
    y = math.cos(dec) * math.sin(ra - _RA_NGP)
    x = math.sin(dec) * math.cos(_DEC_NGP) - math.cos(dec) * math.sin(_DEC_NGP) * math.cos(ra - _RA_NGP)
    l = _L_NCP - math.atan2(y, x)
    return math.degrees(l) % 360.0, math.degrees(b)


def pct(values, qs=(5, 25, 50, 75, 95)):
    if len(values) == 0:
        return {}
    a = np.asarray(values, dtype=float)
    return {f"p{q}": round(float(np.percentile(a, q)), 2) for q in qs}


def load_folder(folder):
    rows = []
    paths = sorted(glob.glob(os.path.join(folder, "annotations*.csv")))
    if not paths:
        print(f"  !! {folder}: no annotations*.csv found")
    for p in paths:
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                r["_folder"] = folder
                rows.append(r)
    return rows


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folders", nargs="+", default=["pn_dataset", "mimic_dataset", "negative_dataset"])
    ap.add_argument("--sample", type=int, default=300, help="images per class to open for pixel statistics")
    ap.add_argument("--report", default="dataset_report.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    rows, seen_files, dup_files = [], set(), 0
    for d in args.folders:
        if not os.path.isdir(d):
            print(f"  !! folder not found: {d}")
            continue
        got = load_folder(d)
        print(f"{d}: {len(got)} annotation rows, {len(os.listdir(os.path.join(d, 'images'))) if os.path.isdir(os.path.join(d, 'images')) else 0} image files")
        for r in got:
            if r["file"] in seen_files:
                dup_files += 1
                continue
            seen_files.add(r["file"])
            rows.append(r)
    if not rows:
        sys.exit("No annotated images found.")

    by_class = defaultdict(list)
    for r in rows:
        by_class[CLASS_NAMES.get((r.get("class") or "").strip(), f"class{r.get('class')}")].append(r)

    report = {"classes": {}, "problems": {}, "warnings": []}
    problems = Counter()
    if dup_files:
        problems["duplicate file names across folders (skipped)"] = dup_files

    print("\n" + "=" * 70)
    for cname, rs in sorted(by_class.items()):
        info = {"images": len(rs)}
        names = Counter(r["name"] for r in rs)
        info["unique_objects"] = len(names)
        info["crops_per_object"] = dict(Counter(names.values()))
        info["subtypes"] = dict(Counter(r.get("subtype") or "-" for r in rs))
        info["source_column"] = dict(Counter(r.get("source") or "?" for r in rs))
        info["image_size_column"] = dict(Counter(r.get("img_size") or "?" for r in rs))

        fov = [fnum(r.get("fov_arcsec")) for r in rs]
        fov = [x for x in fov if x is not None]
        info["fov_arcsec"] = pct(fov)
        info["footprint_deg2_total"] = round(sum((x / 3600.0) ** 2 for x in fov), 3)

        sides, diams = [], []
        for r in rs:
            x0, x1 = fnum(r.get("x0")), fnum(r.get("x1"))
            if x0 is not None and x1 is not None:
                sides.append(x1 - x0)
            d = fnum(r.get("diam_arcsec"))
            if d is not None:
                diams.append(d)
        info["box_side_px"] = pct(sides)
        info["catalog_diam_arcsec"] = pct(diams)

        lb = []
        for r in rs:
            ra, dec = fnum(r.get("ra")), fnum(r.get("dec"))
            if ra is not None and dec is not None:
                lb.append(radec_to_lb(ra, dec))
        absb = [abs(b) for _, b in lb]
        info["abs_galactic_lat_deg"] = pct(absb)
        info["frac_abs_b_lt_10"] = round(float(np.mean(np.array(absb) < 10)), 3) if absb else None

        # pixel statistics from a random sample of real image files
        sample = [rs[i] for i in rng.choice(len(rs), size=min(args.sample, len(rs)), replace=False)]
        gray, means, stds, sizes = [], [], [], Counter()
        for r in sample:
            p = Path(r["_folder"]) / "images" / r["file"]
            try:
                with Image.open(p) as im:
                    sizes[im.size] += 1
                    a = np.asarray(im.convert("RGB"), dtype=np.float32)
            except Exception as e:
                problems[f"unreadable image ({cname})"] += 1
                continue
            chroma = float(np.mean(np.abs(a[..., 0] - a[..., 1]) + np.abs(a[..., 1] - a[..., 2])))
            gray.append(chroma < 2.0)
            g = a.mean(axis=2)
            means.append(float(g.mean()))
            stds.append(float(g.std()))
        info["pixel_sample"] = {
            "n": len(gray),
            "frac_grayscale": round(float(np.mean(gray)), 3) if gray else None,
            "mean_brightness": pct(means, (25, 50, 75)),
            "std_brightness": pct(stds, (25, 50, 75)),
            "image_sizes": {f"{w}x{h}": n for (w, h), n in sizes.items()},
        }
        report["classes"][cname] = info

        print(f"\n[{cname}]  {info['images']} images, {info['unique_objects']} unique objects")
        print(f"  crops per object : {info['crops_per_object']}")
        print(f"  subtypes         : {info['subtypes']}")
        print(f"  survey column    : {info['source_column']}")
        print(f"  grayscale (pixels): {info['pixel_sample']['frac_grayscale']}")
        print(f"  field of view \"   : {info['fov_arcsec']}")
        if sides:
            print(f"  box side (px)    : {info['box_side_px']}")
        print(f"  |galactic lat|   : {info['abs_galactic_lat_deg']}  (frac |b|<10: {info['frac_abs_b_lt_10']})")
        print(f"  image sizes      : {info['pixel_sample']['image_sizes']}")
        print(f"  total footprint  : {info['footprint_deg2_total']} deg^2 (sum of frames, overlaps not removed)")

    # label / image consistency
    print("\n" + "=" * 70 + "\nConsistency checks")
    n_labels_hist = Counter()
    for r in rows:
        folder = Path(r["_folder"])
        stem = Path(r["file"]).stem
        img, lab = folder / "images" / r["file"], folder / "labels" / f"{stem}.txt"
        cls = (r.get("class") or "").strip()
        if not img.exists():
            problems["annotation without image file"] += 1
            continue
        if not lab.exists():
            problems["image without label file"] += 1
            continue
        lines = [ln.split() for ln in lab.read_text().splitlines() if ln.strip()]
        n_labels_hist[(CLASS_NAMES.get(cls, cls), len(lines))] += 1
        if cls == "" and lines:
            problems["background image with a non-empty label"] += 1
        if cls != "" and len(lines) == 0:
            problems["object image with an EMPTY label"] += 1
        for ln in lines:
            if ln[0] != cls:
                problems["label class id != annotation class"] += 1
            try:
                _, cx, cy, w, h = map(float, ln[:5])
            except ValueError:
                problems["malformed label line"] += 1
                continue
            if cx - w / 2 < -1e-3 or cy - h / 2 < -1e-3 or cx + w / 2 > 1 + 1e-3 or cy + h / 2 > 1 + 1e-3:
                problems["box extends outside the image"] += 1
    print(f"  labelled boxes per image: {dict(n_labels_hist)}")
    if problems:
        for k, v in problems.items():
            print(f"  PROBLEM: {k}: {v}")
    else:
        print("  no problems found")
    report["problems"] = dict(problems)
    report["boxes_per_image"] = {f"{c}:{n}": v for (c, n), v in n_labels_hist.items()}

    # shortcut warnings
    warns = []
    cls_list = list(report["classes"])
    def get(c, *path):
        x = report["classes"][c]
        for p in path:
            x = x.get(p) if isinstance(x, dict) else None
        return x
    for i, a in enumerate(cls_list):
        for b in cls_list[i + 1:]:
            ga, gb = get(a, "pixel_sample", "frac_grayscale"), get(b, "pixel_sample", "frac_grayscale")
            if ga is not None and gb is not None and abs(ga - gb) > 0.25:
                warns.append(f"Grayscale fraction differs a lot: {a}={ga} vs {b}={gb} -> the model could learn 'colour = class'.")
            fa, fb = get(a, "fov_arcsec", "p50"), get(b, "fov_arcsec", "p50")
            if fa and fb and max(fa, fb) / min(fa, fb) > 1.5:
                warns.append(f"Median field of view differs: {a}={fa}\" vs {b}={fb}\" -> pixel scale could leak the class.")
            ba, bb = get(a, "abs_galactic_lat_deg", "p50"), get(b, "abs_galactic_lat_deg", "p50")
            if ba is not None and bb is not None and abs(ba - bb) > 15:
                warns.append(f"Median |Galactic latitude| differs: {a}={ba} vs {b}={bb} -> star density could leak the class.")
    report["warnings"] = warns
    print("\n" + "=" * 70 + "\nShortcut warnings")
    print("\n".join("  - " + w for w in warns) if warns else "  none triggered")

    with open(args.report, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nFull report written to {args.report}")


if __name__ == "__main__":
    main()
