#!/usr/bin/env python3
"""
*** H-ALPHA VERSION of make_negatives.py ***
Defaults for the H-alpha datasets: star fields only (the IPHAS / VPHAS+ footprints are the Galactic plane),
1600 of them, all from the halpha source, zoom copied from pn_dataset_ha / mimic_dataset_ha, output negative_dataset_ha.
    python make_negatives_halpha.py --shard 0 --num-shards 8

DEFECT-AWARE VERSION (halpha_fix): an H-alpha frame with survey defects (no-data strip, fill, clipped
rectangle, background seam; see halpha_defects.py) is not saved. The frame is first shifted away from the defect
(staying clear of known objects) and refetched; if that fails, a new random position is drawn, exactly as for a
position outside the footprint. Every attempt goes to <out>/fetch_log[_shardN].csv with a summary at the end.

Build NEGATIVE (background) examples: cutouts with nothing to detect, so the
model learns what NOT to flag.  Two kinds:

    empty      high Galactic latitude (default |b| >= 30 deg): sparse stars,
               mostly blank sky and a few faint galaxies
    starfield  low Galactic latitude (default |b| <= 10 deg): ordinary,
               crowded star fields along the Milky Way

Output (its own folder, so you never have to redo the PN or mimic runs):

    negative_dataset/
        images/   neg_<kind>_<index>.jpg
        labels/   matching EMPTY .txt files (YOLO convention for "no objects")
        annotations_shard<N>.csv   same columns as the other datasets
                                   (box columns blank, class blank)

How they are made
-----------------
* Random sky positions are drawn uniformly over the allowed Galactic-latitude
  band, then thrown away if they fall near any KNOWN PN or mimic (so a frame
  never secretly contains a labelled object).
* Zoom level and survey are copied from your real PN / mimic images
  (their fov_arcsec and source columns), so negatives have the same pixel
  scale and the same mix of Legacy (colour) vs DSS (grey) as the positives.
  Otherwise the model could learn "colour image = no nebula" instead of
  learning what a nebula looks like.
* Everything is seeded, so splitting across workers (--shard/--num-shards)
  gives the same result as one big run, and reruns skip finished images.

Usage
-----
    python make_negatives.py --limit 5                      # quick test
    python make_negatives.py --n-empty 800 --n-starfield 800 --shard 0 --num-shards 8
"""

import argparse
import csv
import glob
import math
import os
import random
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
from PIL import Image

import build_pn_dataset_halpha as bpd
import halpha_defects as hd
from build_pn_dataset_halpha import (DEC_CANDIDATES, RA_CANDIDATES, NoImage, _radec_to_lb, fetch_halpha_recovering,
                              fetch_one, load_mocs, pick, print_recovery_summary, source_limits,
                              survey_candidates)

# IAU J2000 definition of the Galactic frame
RA_NGP, DEC_NGP, L_NCP = map(math.radians, (192.85948, 27.12825, 122.93192))


def galactic_to_radec(l_deg, b_deg):
    l, b = math.radians(l_deg), math.radians(b_deg)
    sin_dec = (math.sin(b) * math.sin(DEC_NGP)
               + math.cos(b) * math.cos(DEC_NGP) * math.cos(L_NCP - l))
    dec = math.asin(max(-1.0, min(1.0, sin_dec)))
    ra = RA_NGP + math.atan2(
        math.cos(b) * math.sin(L_NCP - l),
        math.sin(b) * math.cos(DEC_NGP) - math.cos(b) * math.sin(DEC_NGP) * math.cos(L_NCP - l))
    return math.degrees(ra) % 360.0, math.degrees(dec)


def random_position(kind, rng, empty_min_b, star_max_b):
    """Uniform on the sphere within the latitude band for this kind."""
    l = rng.uniform(0, 360)
    if kind == "empty":
        sb = rng.uniform(math.sin(math.radians(empty_min_b)), 1.0) * rng.choice((-1, 1))
    else:
        sb = rng.uniform(-math.sin(math.radians(star_max_b)), math.sin(math.radians(star_max_b)))
    b = math.degrees(math.asin(sb))
    ra, dec = galactic_to_radec(l, b)
    return ra, dec, l, b


# --------------------------------------------------------------------------
def load_exclusions(paths):
    pts = []
    for path in paths:
        if not os.path.exists(path):
            continue
        with open(path, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        cols = list(rows[0].keys())
        try:
            c_ra = pick(cols, None, RA_CANDIDATES, "RA")
            c_dec = pick(cols, None, DEC_CANDIDATES, "Dec")
        except SystemExit:
            print(f"  (skipping {path}: no RA/Dec columns)")
            continue
        n0 = len(pts)
        for r in rows:
            try:
                pts.append((float(r[c_ra]), float(r[c_dec])))
            except (ValueError, TypeError):
                pass
        print(f"  exclusion list {path}: {len(pts) - n0} positions")
    return np.array(pts) if pts else np.empty((0, 2))


def too_close(ra, dec, pts, radius_arcsec):
    if len(pts) == 0:
        return False
    dra = (pts[:, 0] - ra + 180.0) % 360.0 - 180.0
    dra = dra * math.cos(math.radians(dec))
    return bool(np.any(np.hypot(dra, pts[:, 1] - dec) * 3600.0 < radius_arcsec))


def load_reference(dirs):
    """(source, fov_arcsec) pairs from existing PN / mimic annotation files."""
    refs = []
    for d in dirs:
        for path in sorted(glob.glob(os.path.join(d, "annotations*.csv"))):
            with open(path, newline="") as f:
                for r in csv.DictReader(f):
                    try:
                        refs.append((r["source"], float(r["fov_arcsec"])))
                    except (KeyError, ValueError, TypeError):
                        pass
    return refs


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="negative_dataset_ha")
    ap.add_argument("--n-empty", type=int, default=0, help="number of empty-sky cutouts")
    ap.add_argument("--n-starfield", type=int, default=1600, help="number of star-field cutouts")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--empty-min-b", type=float, default=30.0,
                    help="empty sky: minimum |Galactic latitude| in degrees")
    ap.add_argument("--star-max-b", type=float, default=5.0,
                    help="star fields: maximum |Galactic latitude| in degrees")
    ap.add_argument("--match", nargs="*", default=["pn_dataset_ha", "mimic_dataset_ha"],
                    help="existing dataset folders whose zoom + survey mix to copy")
    ap.add_argument("--exclude", nargs="*",
                    default=["hash_true_pne.csv", "hash_rejected_pne.csv", "mimic_catalog_ha.csv"],
                    help="catalogs of known objects to stay away from")
    ap.add_argument("--tries", type=int, default=40,
                    help="random positions to try for a Legacy cutout before falling back to DSS "
                         "(use ~30 with --force-source halpha, whose footprint is a narrow strip)")
    ap.add_argument("--force-source", default="halpha", choices=["legacy", "dss", "halpha", "hips"],
                    help="use ONLY this image source for every negative (e.g. halpha); zoom is still copied from --match")
    ap.add_argument("--max-blank-frac", type=float, default=hd.DEFAULT_MAX_BAD_FRAC,
                    help="halpha: max fraction of no-data / fill / clipped-patch pixels in a saved frame")
    ap.add_argument("--max-seams", type=int, default=hd.DEFAULT_MAX_SEAMS,
                    help="halpha: max number of background seams in a saved frame")
    ap.add_argument("--max-shifts", type=int, default=2,
                    help="halpha: times a defective frame is moved away from the defect before a new position is drawn")
    ap.add_argument("--max-frames-per-image", type=int, default=20,
                    help="halpha: hard cap on frames (each = 3 requests) spent on one negative")
    ap.add_argument("--fetch-format", default="jpg", choices=["jpg", "fits"])
    ap.add_argument("--moc-dir", default="", help="survey coverage maps (see build_pn_dataset_halpha.py)")
    ap.add_argument("--ls-layer", default="ls-dr10")
    ap.add_argument("--dss-version", default="poss2ukstu_red")
    ap.add_argument("--survey", default="CDS/P/DSS2/color")
    ap.add_argument("--max-upsample", type=float, default=2.0)
    ap.add_argument("--min-fov-arcsec", type=float, default=0.0)
    ap.add_argument("--delay", type=float, default=0.3)
    ap.add_argument("--limit", type=int, default=0, help="only make the first N (testing)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()

    if not (0 <= args.shard < args.num_shards):
        sys.exit("--shard must satisfy 0 <= shard < num-shards")

    out = Path(args.out)
    for d in ("images", "labels"):
        (out / d).mkdir(parents=True, exist_ok=True)

    print("Known objects to avoid:")
    excl = load_exclusions(args.exclude)
    refs = load_reference(args.match)
    if refs:
        n_leg = sum(1 for s, _ in refs if s == "legacy")
        print(f"Copying zoom + survey mix from {len(refs)} existing images "
              f"({100 * n_leg / len(refs):.0f}% Legacy)")
    else:
        print("WARNING: no annotation files found in --match folders; using defaults "
              "(random zoom, Legacy then DSS). Negatives may not match your positives' look.")

    # Same plan for every worker: a shuffled list saying which kind each index is
    kinds = ["empty"] * args.n_empty + ["starfield"] * args.n_starfield
    random.Random(args.seed).shuffle(kinds)
    total = len(kinds)
    if args.limit:
        total = min(total, args.limit)

    opts = Namespace(survey=args.survey, ls_layer=args.ls_layer, dss_version=args.dss_version,
                     max_blank_frac=args.max_blank_frac, max_seams=args.max_seams,
                     max_shifts=args.max_shifts, fetch_format=args.fetch_format, delay=args.delay,
                     min_fov_arcsec=args.min_fov_arcsec, max_upsample=args.max_upsample)

    ann_path = out / (f"annotations_shard{args.shard}.csv" if args.num_shards > 1 else "annotations.csv")
    new_file = not ann_path.exists()
    ann = open(ann_path, "a", newline="")
    w = csv.writer(ann, lineterminator="\n")
    if new_file:
        w.writerow(["file", "name", "ra", "dec", "diam_arcsec", "x0", "y0", "x1", "y1",
                    "img_size", "source", "fov_arcsec", "class", "subtype"])

    if args.force_source == "halpha":
        load_mocs(args.moc_dir)
    log_path = out / ("fetch_log.csv" if args.num_shards == 1 else f"fetch_log_shard{args.shard}.csv")
    new_log = not log_path.exists()
    logf = open(log_path, "a", newline="")
    lw = csv.writer(logf, lineterminator="\n")
    if new_log:
        lw.writerow(["file", "name", "outcome", "survey", "frames", "shifts", "redraws", "defects_seen", "reason"])
    stats = {}

    ok = fail = 0
    mine = [i for i in range(total) if i % args.num_shards == args.shard]
    print(f"Shard {args.shard}/{args.num_shards}: {len(mine)} negatives")

    for n, idx in enumerate(mine, 1):
        kind = kinds[idx]
        stem = f"neg_{kind}_{idx:05d}"
        if (out / "images" / f"{stem}.jpg").exists():
            continue
        rng = random.Random(f"{args.seed}-neg-{idx}")
        pref_src, ref_fov = (refs[rng.randrange(len(refs))] if refs
                             else ("legacy", math.exp(rng.uniform(math.log(67), math.log(512)))))

        img = src = fov = pos = None
        budget = {"frames": args.max_frames_per_image}
        frames = shifts = positions = 0
        seen = []
        # Preferred source first (several random positions, since Legacy has gaps), then fall back
        if args.force_source:
            order = [(args.force_source, args.tries)]
        else:
            order = [(pref_src, args.tries if pref_src == "legacy" else 2)]
            if pref_src != "dss":
                order.append(("dss", 3))
        for cand, tries in order:
            lo_fov, hi_fov = source_limits(cand, args.size, opts)
            f = min(max(ref_fov, lo_fov), hi_fov)       # respect this source's zoom limits
            for _ in range(tries):
                ra, dec, l, b = random_position(kind, rng, args.empty_min_b, args.star_max_b)
                if too_close(ra, dec, excl, max(60.0, 0.75 * f)):
                    continue                             # frame might contain a known object
                if cand == "halpha":
                    if not survey_candidates(ra, dec, f):
                        continue                         # cannot be inside IPHAS / VPHAS+
                    if budget["frames"] <= 0:
                        break
                    positions += 1
                    try:
                        img, ra, dec, info = fetch_halpha_recovering(
                            ra, dec, f, args.size, opts, rng, target=None, budget=budget,
                            accept_centre=lambda r, d: not too_close(r, d, excl, max(60.0, 0.75 * f)))
                        frames += info["frames"]
                        shifts += info["shifts"]
                        seen += info["seen"]
                        l, b = _radec_to_lb(ra, dec)
                    except NoImage as e:
                        info = getattr(e, "info", {})
                        frames += info.get("frames", 0)
                        shifts += info.get("shifts", 0)
                        seen += info.get("seen", [])
                        img = None
                        continue
                else:
                    try:
                        img = fetch_one(cand, ra, dec, f, args.size, opts)
                    except NoImage:
                        continue
                src, fov, pos = cand, f, (ra, dec, l, b)
                break
            if img is not None:
                break
            time.sleep(args.delay)
        if src == "halpha" or args.force_source == "halpha":
            defective = any(not x.endswith(":miss") for x in seen)
            outcome = ("failed" if img is None else
                       "clean" if not defective else
                       "recovered_shift" if shifts and positions == 1 else
                       "recovered_new_position" if positions > 1 else "recovered_other_survey")
            lw.writerow([f"{stem}.jpg", stem, outcome, info.get("survey", "") if img is not None else "", frames,
                         shifts, max(0, positions - 1), " ".join(seen), "" if img is not None else "no clean frame"])
            logf.flush()
            stats[outcome] = stats.get(outcome, 0) + 1
        if img is None:
            print(f"[{n}/{len(mine)}] {stem}: no image from any source")
            fail += 1
            continue

        if img.size != (args.size, args.size):
            img = img.resize((args.size, args.size), Image.LANCZOS)
        img.save(out / "images" / f"{stem}.jpg", quality=95)
        (out / "labels" / f"{stem}.txt").write_text("")      # empty label = background image
        w.writerow([f"{stem}.jpg", stem, f"{pos[0]:.5f}", f"{pos[1]:.5f}", "", "", "", "", "",
                    args.size, src, round(fov, 1), "", kind])
        ann.flush()
        ok += 1
        time.sleep(args.delay)
        if n % 50 == 0:
            print(f"  {n}/{len(mine)} done ({ok} saved, {fail} failed)")

    ann.close()
    logf.close()
    print(f"Done. {ok} negatives saved to {out}/ ({fail} failed).")
    print_recovery_summary({("failed: no clean frame" if k == "failed" else k): v for k, v in stats.items()})


if __name__ == "__main__":
    main()
