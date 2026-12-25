#!/usr/bin/env python3
"""
Step 1 of the compact-object evaluation (problem 1 of the referee review).

The main benchmark left out every PN smaller than 6 arcsec. This script prepares the catalogues for a SECOND,
separate test set that contains exactly those objects, plus mimics of the same small size.

    # a) compact true PNe from HASH (needs only hash_true_pne.csv; runs anywhere, no network)
    python make_compact_catalogs.py pn   --hash hash_true_pne.csv --min 2 --max 6 --out pn_compact_catalog.csv

    # b) AFTER running make_mimic_catalog_halpha.py with --min-diam-arcsec 1 --max-diam-arcsec 6 (see README_compact.md):
    #    remove every compact mimic that sits within 30" of an object the models were already trained on
    python make_compact_catalogs.py mimics --catalog mimic_catalog_compact.csv \
           --against mimic_catalog_ha.csv hash_true_pne.csv --radius 30 --out mimic_catalog_compact_clean.csv

Why (b): the models were trained on the earlier mimics. If the same SIMBAD object came back here, the test would
reuse a training object, which is the leakage the paper is about. (a) needs no such step: the old PN set has no
object below 6 arcsec, and any HASH PN at the same position as an old object is the same object, so it is removed too.

Only numpy + the standard library are used.
"""
import argparse
import csv
import math
import sys
from collections import Counter

import numpy as np

RA_CANDIDATES = ["DRAJ2000", "draj2000", "RAJ2000", "RA", "ra"]
DEC_CANDIDATES = ["DDECJ2000", "ddecj2000", "DECJ2000", "DEC", "Dec", "dec"]
DIAM_CANDIDATES = ["MajDiam", "majdiam", "MajDiam_arcsec", "Diam", "diam", "Size"]


def pick(cols, cands):
    for c in cands:
        if c in cols:
            return c
    sys.exit(f"none of {cands} found in columns {cols}")


def radec_to_lb(ra_deg, dec_deg):
    """Same J2000 -> Galactic formula as build_pn_dataset_halpha._radec_to_lb (vectorised)."""
    ra0, dec0, l0 = map(math.radians, (192.85948, 27.12825, 122.93192))
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    sin_b = np.sin(dec) * math.sin(dec0) + np.cos(dec) * math.cos(dec0) * np.cos(ra - ra0)
    b = np.arcsin(np.clip(sin_b, -1, 1))
    y = np.cos(dec) * np.sin(ra - ra0)
    x = np.sin(dec) * math.cos(dec0) - np.cos(dec) * math.sin(dec0) * np.cos(ra - ra0)
    return np.degrees(l0 - np.arctan2(y, x)) % 360.0, np.degrees(b)


def in_footprint(ra, dec):
    """Generous IPHAS / VPHAS+ footprint, the rule halpha_survey_order() in the builder uses."""
    l, b = radec_to_lb(np.asarray(ra, float), np.asarray(dec, float))
    iphas = (l >= 25) & (l <= 220) & (np.abs(b) <= 7)
    vphas = (np.asarray(dec) <= 6) & (np.abs(b) <= 12)
    return iphas | vphas


def read_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def positions(path):
    rows = read_rows(path)
    cols = list(rows[0].keys())
    c_ra, c_dec = pick(cols, RA_CANDIDATES), pick(cols, DEC_CANDIDATES)
    out = []
    for r in rows:
        try:
            out.append((float(r[c_ra]), float(r[c_dec])))
        except (ValueError, TypeError):
            pass
    return np.array(out).reshape(-1, 2)


def nearest_sep_arcsec(ra, dec, ref):
    """Distance in arcsec from each (ra, dec) to the closest row of ref (N x 2, deg). Small-angle, with cos(dec)."""
    if len(ref) == 0:
        return np.full(len(ra), np.inf)
    out = np.empty(len(ra))
    for i, (a, d) in enumerate(zip(ra, dec)):
        dd = (ref[:, 1] - d)
        da = (ref[:, 0] - a + 180.0) % 360.0 - 180.0
        sep = np.hypot(da * math.cos(math.radians(d)), dd) * 3600.0
        out[i] = sep.min()
    return out


def cmd_pn(args):
    rows = read_rows(args.hash)
    cols = list(rows[0].keys())
    c_ra, c_dec, c_d = pick(cols, RA_CANDIDATES), pick(cols, DEC_CANDIDATES), pick(cols, DIAM_CANDIDATES)
    keep = []
    for r in rows:
        try:
            d, ra, dec = float(r[c_d]), float(r[c_ra]), float(r[c_dec])
        except (ValueError, TypeError):
            continue
        if args.min <= d < args.max:
            keep.append((r, d, ra, dec))
    print(f"HASH true PNe: {len(rows)} rows, {len(keep)} with {args.min} <= D < {args.max} arcsec")
    ra = np.array([k[2] for k in keep])
    dec = np.array([k[3] for k in keep])
    inside = in_footprint(ra, dec)
    print(f"  inside the IPHAS / VPHAS+ footprint rule: {int(inside.sum())}")
    bins = [(2, 3), (3, 4), (4, 5), (5, 6)]
    print("  by size (all / in footprint):",
          {f"{lo}-{hi}": (int(sum(lo <= k[1] < hi for k in keep)),
                          int(sum(lo <= k[1] < hi and ins for k, ins in zip(keep, inside)))) for lo, hi in bins})
    if args.exclude_positions:
        ref = np.vstack([positions(p) for p in args.exclude_positions])
        sep = nearest_sep_arcsec(ra, dec, ref)
        close = sep < args.radius
        print(f"  within {args.radius}\" of an object already in the main benchmark: {int(close.sum())} (removed)")
        keep = [k for k, c in zip(keep, close) if not c]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r, *_ in keep:
            w.writerow(r)
    print(f"wrote {args.out}: {len(keep)} compact PNe")


def cmd_mimics(args):
    rows = read_rows(args.catalog)
    cols = list(rows[0].keys())
    c_ra, c_dec = pick(cols, RA_CANDIDATES), pick(cols, DEC_CANDIDATES)
    ra = np.array([float(r[c_ra]) for r in rows])
    dec = np.array([float(r[c_dec]) for r in rows])
    ref = np.vstack([positions(p) for p in args.against])
    sep = nearest_sep_arcsec(ra, dec, ref)
    close = sep < args.radius
    print(f"{len(rows)} compact mimics read; {int(close.sum())} lie within {args.radius}\" of an object the models "
          f"were trained on -> removed")
    keep = [r for r, c in zip(rows, close) if not c]
    types = Counter(r.get("mimic_type", "?") for r in keep)
    print("  kept by type:", dict(types))
    src = Counter(r.get("diam_source", "?") for r in keep)
    print("  size source:", dict(src), "(sampled = drawn from the compact-PN size distribution)")
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(keep)
    print(f"wrote {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pn")
    a.add_argument("--hash", required=True)
    a.add_argument("--min", type=float, default=2.0, help="smaller objects give boxes below the builder's minimum")
    a.add_argument("--max", type=float, default=6.0)
    a.add_argument("--exclude-positions", nargs="*", default=[],
                   help="catalogues of objects already in the main benchmark (e.g. mimic_catalog_ha.csv)")
    a.add_argument("--radius", type=float, default=30.0)
    a.add_argument("--out", default="pn_compact_catalog.csv")
    a.set_defaults(fn=cmd_pn)
    b = sub.add_parser("mimics")
    b.add_argument("--catalog", required=True)
    b.add_argument("--against", nargs="+", required=True)
    b.add_argument("--radius", type=float, default=30.0)
    b.add_argument("--out", default="mimic_catalog_compact_clean.csv")
    b.set_defaults(fn=cmd_mimics)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
