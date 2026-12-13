#!/usr/bin/env python3
"""
Coverage check for the RAW-FRAME option. Answers, before any big download or rebuild:

  1. How many catalogue objects (true PNe and mimics) get a clean raw tile in all three bands (H-alpha, r, i)?
  2. Of the tiles that are covered, how many are clean (no-data, saturated blocks, lines, seams)?
  3. Which raw frame files are actually needed, and how big they are (the download estimate).

It runs on the raw frames you have downloaded so far. Use a SAMPLE first (for example one or two fields per
region), then the numbers extrapolate to the full catalogue; the report prints the extrapolation.

Usage (on Longleaf, in the project folder, after `pip install astropy` is not needed: astropy is in pndet):

    python raw_coverage_check.py --index raw_index.csv \
        --pn hash_true_pne.csv --mimic mimic_catalog_ha.csv --placements 3 --out coverage_report

    --index       raw_index.csv made by:  python raw_frames.py index --folder <raw frames folder> --out raw_index.csv
    --placements  random placements tried per object (the planner would draw one; more = closer to a real build)
    --limit       only the first N objects (quick look)
    --qc          also run the defect check on every covered tile (slower; gives the clean-tile rate)

Writes  <out>_objects.csv  (one row per object: covered yes/no, placements that worked, defects found)
        <out>_summary.txt  (the numbers, and the extrapolation to the full catalogue)
"""
import argparse
import csv
import math
import os
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import halpha_defects as hd
import raw_frames as rf
from build_pn_dataset_halpha import (DEC_CANDIDATES, DIAM_CANDIDATES, NAME_CANDIDATES, RA_CANDIDATES, NoImage,
                                     plan_cutout)

FOV_MIN = 134.0          # same floor as the builders (arcsec)
FRAC_RANGE = (0.12, 0.50)


def load_objects(path, kind, limit=0):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    cols = list(rows[0].keys()) if rows else []

    def pick(cands):
        return next((c for c in cands if c in cols), None)

    c_ra, c_dec, c_diam = pick(RA_CANDIDATES), pick(DEC_CANDIDATES), pick(DIAM_CANDIDATES)
    c_name = pick(NAME_CANDIDATES)
    out = []
    for i, r in enumerate(rows):
        try:
            ra, dec, diam = float(r[c_ra]), float(r[c_dec]), float(r[c_diam])
        except (TypeError, ValueError, KeyError):
            continue
        if diam < 6.0:                         # same minimum size as the builders
            continue
        name = (r[c_name].strip() if c_name and r.get(c_name) else f"{kind}{i}")
        out.append(dict(name=name, kind=kind, ra=ra, dec=dec, diam=diam))
    return out[:limit] if limit else out


def check_object(ri, obj, n_placements, do_qc, seed):
    """Try n random placements (like the planner). Returns dict of results for this object."""
    res = dict(covered=0, tried=0, clean=0, defects=Counter(), files=set(), fov=None)
    for k in range(n_placements):
        rng = random.Random(f"{seed}-{obj['name']}-{k}")
        plan = plan_cutout(obj["ra"], obj["dec"], obj["diam"], 512, rng, pad=1.15,
                           frac_range=FRAC_RANGE, min_fov_arcsec=FOV_MIN)
        if plan is None:
            continue
        res["tried"] += 1
        fov = plan["fov_arcsec"]
        ra_c, dec_c = plan["ra_c"], plan["dec_c"]
        if not ri.covers(ra_c, dec_c, fov):
            continue
        res["covered"] += 1
        res["fov"] = fov
        tra, tdec = ri._test_points(ra_c, dec_c, fov)
        for b in rf.BANDS:
            for row in ri._candidates(b, ra_c, dec_c, fov / 3600 / 2 * math.sqrt(2)):
                if ri._inside(row, tra, tdec):
                    res["files"].add(row["file"])
                    break
        if do_qc:
            try:
                bands = ri.fetch(ra_c, dec_c, fov)
            except NoImage as e:
                res["defects"]["fetch: " + str(e)[:50]] += 1
                continue
            except rf.NoRaw as e:
                res["defects"]["no-data: " + str(e)[:50]] += 1
                continue
            rep = hd.find_defects(bands)
            if hd.is_defective(rep):
                cat = hd.main_category(rep)
                res["defects"][cat] += 1
            else:
                res["clean"] += 1
        if not do_qc:
            break                              # one covered placement is enough for the coverage question
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", required=True)
    ap.add_argument("--pn", default="hash_true_pne.csv")
    ap.add_argument("--mimic", default="mimic_catalog_ha.csv")
    ap.add_argument("--placements", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--qc", action="store_true")
    ap.add_argument("--margin", type=int, default=8)
    ap.add_argument("--out", default="coverage_report")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ri = rf.RawIndex(args.index, margin=args.margin)
    objs = []
    for path, kind in ((args.pn, "pn"), (args.mimic, "mimic")):
        if Path(path).exists():
            objs += load_objects(path, kind, args.limit)
        else:
            print(f"(skipping {path}: not found)")
    if not objs:
        sys.exit("no objects loaded")

    rows, per_kind = [], {}
    all_files = set()
    for n, o in enumerate(objs, 1):
        r = check_object(ri, o, args.placements, args.qc, args.seed)
        all_files |= r["files"]
        ok = r["covered"] > 0
        d = per_kind.setdefault(o["kind"], Counter())
        d["objects"] += 1
        d["covered"] += ok
        d["clean"] += r["clean"]
        d["defective"] += sum(r["defects"].values())
        for k, v in r["defects"].items():
            d["def:" + k] += v
        rows.append([o["name"], o["kind"], round(o["ra"], 5), round(o["dec"], 5), round(o["diam"], 2),
                     int(ok), r["covered"], r["tried"], r["clean"], sum(r["defects"].values()),
                     ";".join(f"{k}={v}" for k, v in r["defects"].items()), len(r["files"])])
        if n % 200 == 0:
            print(f"  {n}/{len(objs)} objects checked")

    out = Path(args.out)
    with open(f"{out}_objects.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["name", "kind", "ra", "dec", "diam_arcsec", "covered", "placements_ok", "placements_tried",
                    "clean_tiles", "defective_tiles", "defect_detail", "files_used"])
        w.writerows(rows)

    total_bytes = sum(os.path.getsize(p) for p in all_files if os.path.exists(p))
    lines = [f"Index: {args.index}  ({len(ri.rows)} CCD images; bands: "
             + ", ".join(f"{b}={len(ri.by_band[b]['rows'])}" for b in rf.BANDS) + ")",
             f"Objects checked: {len(objs)}   placements per object: {args.placements}"]
    for kind, d in per_kind.items():
        cov = d["covered"] / max(d["objects"], 1)
        lines.append(f"  {kind:6s}: {d['covered']}/{d['objects']} objects have a covered tile ({100 * cov:.1f}%)")
        if args.qc:
            tot = d["clean"] + d["defective"]
            lines.append(f"           clean tiles {d['clean']}, defective {d['defective']} "
                         f"({100 * d['defective'] / max(tot, 1):.1f}% of covered tiles)")
            for k in sorted(x for x in d if x.startswith("def:")):
                lines.append(f"             {k[4:]:<40s} {d[k]}")
    lines.append(f"Raw frame files needed by these tiles: {len(all_files)}, {total_bytes / 1e9:.2f} GB on disk here")
    lines.append("")
    lines.append("Extrapolation to the full catalogue: if the sample is a random subset of the fields, the covered")
    lines.append("fraction above is the expected fraction of the full catalogue with a raw tile. The download is roughly")
    lines.append("(files per covered object) x (objects) x (file size) in the same proportion; check the file sizes on the")
    lines.append("archive before downloading everything.")
    text = "\n".join(lines)
    Path(f"{out}_summary.txt").write_text(text + "\n")
    print(text)
    print(f"\nwrote {out}_objects.csv and {out}_summary.txt")


if __name__ == "__main__":
    main()
