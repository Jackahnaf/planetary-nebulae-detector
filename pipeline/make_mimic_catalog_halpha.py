#!/usr/bin/env python3
"""
*** H-ALPHA VERSION of make_mimic_catalog.py ***
Defaults are set for the H-alpha datasets: only objects inside the IPHAS / VPHAS+ footprints, no galaxies,
sizes >= 6 arcsec, output mimic_catalog_ha.csv. Short form:
    python make_mimic_catalog_halpha.py --pn-catalog hash_true_pne.csv --hash-rejected hash_rejected_pne.csv

Build the catalog for the "mimic" class: objects that look like planetary
nebulae (PNe) but are not.

Two sources are combined into one CSV:
  1. HASH "rejected" objects (PNstat = N): things once listed as PNe that HASH
     has since rejected. You export these from the HASH web interface.
  2. SIMBAD objects of the types commonly confused with PNe, fetched by this
     script via SIMBAD's public TAP service:
         G    galaxies                 HII  H II regions
         RNe  reflection nebulae       SNR  supernova remnants
         Sy*  symbiotic stars          pA*  post-AGB (evolved) stars

Output: mimic_catalog.csv with columns
    Name, DRAJ2000, DDECJ2000, MajDiam, mimic_type, diam_source
which build_pn_dataset_halpha.py / build_mimic_dataset_halpha.py read directly.

Sizes
-----
The square drawn around a mimic needs a diameter. HASH and SIMBAD only have
sizes for some objects (SIMBAD: galaxies only). Where a size is missing, one is
sampled at random from the size distribution of your true-PN catalog, so a
mimic's box size never gives away its class. These rows are marked
diam_source = "sampled"; the box on them is nominal, not measured.

Usage
-----
    python make_mimic_catalog.py --pn-catalog hash_true_pne.csv \
        --hash-rejected hash_rejected_pne.csv --out mimic_catalog.csv

Run it once on a machine with internet (a Longleaf login node is fine).
"""

import argparse
import csv
import io
import math
import random
import sys
import time

import numpy as np
import requests

from build_pn_dataset_halpha import (DEC_CANDIDATES, DIAM_CANDIDATES, NAME_CANDIDATES,
                              RA_CANDIDATES, STATUS_CANDIDATES, halpha_survey_order, pick)

# SIMBAD's main server (Strasbourg), its Harvard mirror, and the older Strasbourg alias.
# Tried in this order; the first that answers with real data wins.
SIMBAD_TAP_ENDPOINTS = [
    "https://simbad.cds.unistra.fr/simbad/sim-tap/sync",
    "https://simbad.harvard.edu/simbad/sim-tap/sync",
    "https://simbad.u-strasbg.fr/simbad/sim-tap/sync",
]

LABELS = {
    "G": "galaxy",
    "HII": "hii_region",
    "RNe": "reflection_nebula",
    "SNR": "supernova_remnant",
    "Sy*": "symbiotic_star",
    "pA*": "post_agb_star",
}


# --------------------------------------------------------------------------
def read_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"{path} is empty.")
    return rows


def load_pn_positions_and_sizes(path, min_d, max_d, inside=None):
    """True-PN coordinates (to avoid contaminating mimics) and sizes (to sample from)."""
    rows = read_rows(path)
    cols = list(rows[0].keys())
    c_ra = pick(cols, None, RA_CANDIDATES, "RA")
    c_dec = pick(cols, None, DEC_CANDIDATES, "Dec")
    c_d = pick(cols, None, DIAM_CANDIDATES, "diameter")
    c_stat = next((c for c in STATUS_CANDIDATES if c in cols), None)
    pos, sizes, n_usable = [], [], 0
    for r in rows:
        try:
            pos.append((float(r[c_ra]), float(r[c_dec])))      # every listed PN, for de-duplication
        except (ValueError, TypeError):
            continue
        if c_stat and r[c_stat].strip().upper() not in ("T", "TRUE"):
            continue                                           # sizes: true PNe only
        if inside is not None and not inside(float(r[c_ra]), float(r[c_dec])):
            continue                                           # outside the image footprint: not usable
        try:
            d = float(r[c_d])
            if d >= min_d:
                n_usable += 1                                  # PNe the dataset builder will keep
            if min_d <= d <= max_d:
                sizes.append(d)
        except (ValueError, TypeError):
            pass
    if not sizes:
        sys.exit("No usable diameters in the PN catalog to sample from.")
    return np.array(pos), sizes, n_usable


def load_hash_rejected(path, max_d):
    rows = read_rows(path)
    cols = list(rows[0].keys())
    c_ra = pick(cols, None, RA_CANDIDATES, "RA")
    c_dec = pick(cols, None, DEC_CANDIDATES, "Dec")
    c_d = next((c for c in DIAM_CANDIDATES if c in cols), None)
    c_n = next((c for c in NAME_CANDIDATES if c in cols), None)
    out = []
    for i, r in enumerate(rows):
        try:
            ra, dec = float(r[c_ra]), float(r[c_dec])
        except (ValueError, TypeError):
            continue
        d = None
        if c_d:
            try:
                d = float(r[c_d])
            except (ValueError, TypeError):
                d = None
            if d is not None and (d <= 0 or d > max_d):
                continue                                # measured size outside range
        name = r[c_n].strip() if c_n and r[c_n] else f"hashN{i}"
        out.append(dict(name=f"hashN_{name}", ra=ra, dec=dec, diam=d,
                        mimic_type="hash_rejected"))
    return out


# --------------------------------------------------------------------------
def tap_query(adql, timeout=90):
    """POST an ADQL query to SIMBAD (trying each endpoint); return a list of dict rows."""
    errors = []
    for url in SIMBAD_TAP_ENDPOINTS:
        host = url.split("/")[2]
        try:
            r = requests.post(url, timeout=timeout, data={
                "REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql})
        except requests.RequestException as e:
            errors.append(f"{host}: {type(e).__name__}")
            continue
        ctype = r.headers.get("content-type", "")
        # A real answer is CSV. An HTML page (even with HTTP 200) means a proxy/firewall
        # or error page got in the way rather than SIMBAD.
        if r.status_code == 200 and "html" not in ctype.lower() and r.text.strip():
            if SIMBAD_TAP_ENDPOINTS[0] != url:            # remember the server that works
                SIMBAD_TAP_ENDPOINTS.remove(url)
                SIMBAD_TAP_ENDPOINTS.insert(0, url)
                print(f"[using {host}]", end=" ", flush=True)
            return list(csv.DictReader(io.StringIO(r.text)))
        kind = "an HTML page (blocked or wrong endpoint?)" if "html" in ctype.lower() else r.text[:120].strip()
        errors.append(f"{host}: HTTP {r.status_code}, {kind}")
    raise RuntimeError(" | ".join(errors))


def fetch_simbad_type(code, per_type, min_d, max_d, bands=12, oversample=3, delay=0.5):
    """Sample ~per_type objects of one SIMBAD type, spread across all RA bands."""
    top = max(5, math.ceil(per_type * oversample / bands))
    pool = []
    for b in range(bands):
        lo, hi = b * 360.0 / bands, (b + 1) * 360.0 / bands
        size_cond = ""
        if code == "G":                                   # only galaxies carry a size in SIMBAD
            size_cond = f" AND galdim_majaxis >= {min_d / 60:.4f} AND galdim_majaxis <= {max_d / 60:.4f}"
        rows = None
        for otype in (f"{code}..", code):                 # '..' = include all subtypes
            adql = (f"SELECT TOP {top} main_id, ra, dec, otype, galdim_majaxis FROM basic "
                    f"WHERE otype = '{otype}' AND ra >= {lo} AND ra < {hi} "
                    f"AND dec IS NOT NULL{size_cond}")
            rows = tap_query(adql)
            if rows:
                break
        pool.extend(rows or [])
        time.sleep(delay)
    return pool


def simbad_rows_to_objects(code, rows):
    out = []
    for r in rows:
        try:
            ra, dec = float(r["ra"]), float(r["dec"])
        except (ValueError, TypeError, KeyError):
            continue
        d = None
        if code == "G":
            try:
                d = float(r["galdim_majaxis"]) * 60.0     # arcmin -> arcsec
            except (ValueError, TypeError, KeyError):
                d = None
        out.append(dict(name=f"{LABELS[code]}_{r['main_id'].strip()}", ra=ra, dec=dec,
                        diam=d, mimic_type=LABELS[code]))
    return out


# --------------------------------------------------------------------------
def near_any(ra, dec, pn_pos, radius_arcsec):
    """True if (ra, dec) is within radius of any true PN (small-angle approximation)."""
    dra = (pn_pos[:, 0] - ra) * math.cos(math.radians(dec))
    ddec = pn_pos[:, 1] - dec
    return bool(np.any(np.hypot(dra, ddec) * 3600.0 < radius_arcsec))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pn-catalog", required=True, help="your true-PN CSV (for sizes + de-duplication)")
    ap.add_argument("--hash-rejected", help="HASH export of rejected objects (PNstat = N), optional")
    ap.add_argument("--out", default="mimic_catalog_ha.csv")
    ap.add_argument("--types", default="HII,RNe,SNR,Sy*,pA*",
                    help="comma-separated SIMBAD type codes to include")
    ap.add_argument("--total", type=int, default=0,
                    help="how many mimics to build in total (default 0 = match the number of "
                         "usable true PNe in --pn-catalog, so the classes are balanced)")
    ap.add_argument("--hash-fraction", type=float, default=0.5,
                    help="share of --total taken from HASH rejected objects (if --hash-rejected given); "
                         "the rest is split evenly across the SIMBAD types")
    ap.add_argument("--min-diam-arcsec", type=float, default=6.0)
    ap.add_argument("--max-diam-arcsec", type=float, default=300.0)
    ap.add_argument("--exclude-radius", type=float, default=30.0,
                    help="drop anything within this many arcsec of a true PN")
    ap.add_argument("--allow-partial", action="store_true",
                    help="write the catalog even if some SIMBAD types failed (default: stop with an error)")
    ap.add_argument("--footprint", default="halpha", choices=["none", "halpha"],
                    help="halpha: keep only objects that can lie inside IPHAS / VPHAS+ (and count only PNe there)")
    ap.add_argument("--oversample", type=float, default=12.0,
                    help="how many times more SIMBAD objects to fetch than needed (raise to ~12 with --footprint)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    inside = (lambda ra, dec: bool(halpha_survey_order(ra, dec))) if args.footprint == "halpha" else None

    rng = random.Random(args.seed)
    pn_pos, pn_sizes, n_usable = load_pn_positions_and_sizes(
        args.pn_catalog, args.min_diam_arcsec, args.max_diam_arcsec, inside)
    print(f"True-PN catalog: {len(pn_pos)} positions, {n_usable} true PNe >= "
          f"{args.min_diam_arcsec} arcsec, {len(pn_sizes)} usable sizes")

    types = [t.strip() for t in args.types.split(",") if t.strip()]
    bad = [t for t in types if t not in LABELS]
    if bad:
        sys.exit(f"Unknown type(s) {bad}. Choose from {list(LABELS)}")
    total = args.total or n_usable
    hash_n = int(total * args.hash_fraction) if args.hash_rejected else 0
    per_type = math.ceil((total - hash_n) / max(len(types), 1))
    print(f"Target: {total} mimics = up to {hash_n} from HASH + {per_type} per SIMBAD type x {len(types)}")

    objs = []

    if args.hash_rejected:
        h = load_hash_rejected(args.hash_rejected, args.max_diam_arcsec)
        if inside is not None:
            h = [o for o in h if inside(o["ra"], o["dec"])]
        rng.shuffle(h)
        h = h[:hash_n]
        print(f"HASH rejected: kept {len(h)}" + (f" (asked for {hash_n}; fewer usable rows in your file)" if len(h) < hash_n else ""))
        objs += h
        # if HASH had fewer usable rows than asked for, SIMBAD makes up the difference
        per_type = math.ceil((total - len(h)) / max(len(types), 1))
        print(f"Adjusted: {per_type} per SIMBAD type")

    failed = []
    for code in types:
        print(f"SIMBAD {code} ({LABELS[code]}) ...", end=" ", flush=True)
        try:
            pool = simbad_rows_to_objects(code, fetch_simbad_type(
                code, per_type, args.min_diam_arcsec, args.max_diam_arcsec, oversample=args.oversample))
            if inside is not None:
                pool = [o for o in pool if inside(o["ra"], o["dec"])]
        except RuntimeError as e:
            print(f"FAILED ({e})")
            failed.append(code)
            if len(failed) == 1 and code == types[0]:
                break                       # first query failed: SIMBAD unreachable, don't repeat 5 more times
            continue
        rng.shuffle(pool)
        pool = pool[:per_type]
        print(f"{len(pool)} objects")
        objs += pool

    if failed and not args.allow_partial:
        sys.exit(f"\nERROR: SIMBAD queries failed for {failed}, so no catalog was written.\n"
                 "Most likely this machine can't reach SIMBAD. Run this script on a computer with "
                 "normal internet access (e.g. your laptop) and upload the resulting mimic_catalog.csv, "
                 "or rerun with --allow-partial to keep what was fetched.")

    # Drop true-PN lookalikes by position, fill in missing sizes, write out
    kept, dropped = [], 0
    seen = set()
    for o in objs:
        if near_any(o["ra"], o["dec"], pn_pos, args.exclude_radius):
            dropped += 1
            continue
        key = (round(o["ra"], 4), round(o["dec"], 4))
        if key in seen:
            continue
        seen.add(key)
        if o["diam"] is None:
            o["diam"], o["diam_source"] = rng.choice(pn_sizes), "sampled"
        else:
            o["diam_source"] = "catalog"
        kept.append(o)
    print(f"Dropped {dropped} objects sitting on top of a true PN")

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["Name", "DRAJ2000", "DDECJ2000", "MajDiam", "mimic_type", "diam_source"])
        for o in kept:
            w.writerow([o["name"], f"{o['ra']:.6f}", f"{o['dec']:.6f}",
                        f"{o['diam']:.2f}", o["mimic_type"], o["diam_source"]])

    counts = {}
    for o in kept:
        counts[o["mimic_type"]] = counts.get(o["mimic_type"], 0) + 1
    print(f"\nWrote {len(kept)} mimics to {args.out}")
    for k, v in sorted(counts.items()):
        print(f"  {k:20s} {v}")


if __name__ == "__main__":
    main()
