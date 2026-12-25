#!/usr/bin/env python3
"""
Can we get H-alpha images for your PNe?  Run this BEFORE rebuilding any dataset.

It asks the CDS hips2fits service for a small H-alpha cutout at each PN position from two surveys
(the ones used by the paper) and reports:
  * whether the service is reachable from this machine (main server and mirror)
  * what fraction of your PNe fall inside IPHAS (northern plane) / VPHAS+ (southern plane + bulge)
  * which PNe are covered  -> halpha_coverage.csv
  * a few full-size sample cutouts (halpha_check/), preferring PNe that were faint in your DSS images

    python check_halpha.py --catalog hash_true_pne.csv            # all PNe, ~2 small requests each
    python check_halpha.py --catalog hash_true_pne.csv --n 300    # quick look at a random 300

HiPS ids (from the CDS HiPS list):  CDS/P/IPHAS/DR2/halpha   CDS/P/VPHAS/DR4/Halpha
Footprints: IPHAS |b|<5, l=30-215 deg;  VPHAS+ |b|<5 at all longitudes south of the celestial equator,
plus |b|<10 around the Galactic bulge.
"""
import argparse
import csv
import io
import random
import time
from argparse import Namespace
from collections import Counter
from pathlib import Path

import numpy as np
import requests
from PIL import Image

from build_pn_dataset_halpha import load_catalog
from pndet_common import radec_to_lb

HOSTS = ["https://alasky.cds.unistra.fr/hips-image-services/hips2fits",
         "https://alaskybis.cds.unistra.fr/hips-image-services/hips2fits"]
SURVEYS = {"iphas": "CDS/P/IPHAS/DR2/halpha", "vphas": "CDS/P/VPHAS/DR4/Halpha"}
# Candidate HiPS ids for the other bands (r and i give the continuum the paper combines with H-alpha).
# --probe tests which of these actually answer.
CANDIDATES = {
    "iphas": ["CDS/P/IPHAS/DR2/halpha", "CDS/P/IPHAS/DR2/r", "CDS/P/IPHAS/DR2/i", "CDS/P/IPHAS/DR2/red",
              "CDS/P/IPHAS/DR2/color"],
    "vphas": ["CDS/P/VPHAS/DR4/Halpha", "CDS/P/VPHAS/DR4/halpha", "CDS/P/VPHAS/DR4/r", "CDS/P/VPHAS/DR4/i",
              "CDS/P/VPHAS/DR4/g", "CDS/P/VPHAS/DR4/color"],
}


def cutout(hosts, hips, ra, dec, fov_arcsec, size, timeout=60):
    """Returns (image or None, host_used, note). note is '' on success."""
    notes = []
    for host in hosts:
        try:
            r = requests.get(host, timeout=timeout, params={
                "hips": hips, "width": size, "height": size, "fov": fov_arcsec / 3600.0, "projection": "TAN",
                "coordsys": "icrs", "rotation_angle": 0.0, "ra": ra, "dec": dec, "format": "jpg"})
        except requests.RequestException as e:
            notes.append(f"{host.split('/')[2]}: {type(e).__name__}")
            continue
        if r.status_code == 200 and r.headers.get("content-type", "").startswith("image"):
            return Image.open(io.BytesIO(r.content)).convert("L"), host, ""
        notes.append(f"{host.split('/')[2]}: HTTP {r.status_code}")
    return None, None, "; ".join(notes)


def is_blank(img):
    a = np.asarray(img, dtype=np.float32)
    return a.std() < 1.0 or a.mean() < 2.0


def maybe_in_footprint(survey, ra, dec):
    """Generous pre-filter so we don't send requests that cannot possibly be covered."""
    l, b = radec_to_lb(ra, dec)
    if survey == "iphas":
        return 25 <= l <= 220 and abs(b) <= 7
    return dec <= 6 and abs(b) <= 12


def safe(name):
    return "".join(ch if ch.isalnum() or ch in "-_+." else "_" for ch in name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--n", type=int, default=0, help="random subset size (0 = all)")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--detectability", default="detectability.csv")
    ap.add_argument("--out", default="halpha_check")
    ap.add_argument("--delay", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--probe", action="store_true",
                    help="also test which r / i / colour HiPS ids exist for each survey (needs covered PNe)")
    args = ap.parse_args()

    cat = load_catalog(args.catalog, Namespace(ra_col=None, dec_col=None, diam_col=None, name_col=None, status="T"))
    rng = random.Random(args.seed)
    if args.n and args.n < len(cat):
        cat = rng.sample(cat, args.n)
    print(f"checking {len(cat)} PNe")

    host_ok, fails, rows = Counter(), Counter(), []
    hosts = list(HOSTS)
    for i, pn in enumerate(cat, 1):
        row = dict(name=pn["name"], ra=pn["ra"], dec=pn["dec"], diam=pn["diam"], iphas=0, vphas=0)
        for key, hips in SURVEYS.items():
            if not maybe_in_footprint(key, pn["ra"], pn["dec"]):
                continue
            img, host, note = cutout(hosts, hips, pn["ra"], pn["dec"], 60.0, 64)
            if img is None:
                fails[note] += 1
                continue
            host_ok[host] += 1
            if host != hosts[0]:                       # remember the server that works
                hosts.remove(host); hosts.insert(0, host)
            row[key] = 0 if is_blank(img) else 1
            time.sleep(args.delay)
        rows.append(row)
        if i % 200 == 0:
            print(f"  {i}/{len(cat)}")

    out = Path(args.out); out.mkdir(exist_ok=True)
    with open("halpha_coverage.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    n = len(rows)
    both = sum(1 for r in rows if r["iphas"] and r["vphas"])
    any_ = sum(1 for r in rows if r["iphas"] or r["vphas"])
    big = [r for r in rows if r["diam"] >= 10]
    print("\n=== service ===")
    if host_ok:
        for h, c in host_ok.items():
            print(f"  {h.split('/')[2]}: {c} successful requests")
    else:
        print("  NO successful request from any host")
    if fails:
        print("  failures:", dict(fails.most_common(4)))
    print("\n=== coverage (non-blank H-alpha image at the PN position) ===")
    print(f"  IPHAS (north)  : {sum(r['iphas'] for r in rows)} of {n}")
    print(f"  VPHAS+ (south) : {sum(r['vphas'] for r in rows)} of {n}")
    print(f"  either survey  : {any_} of {n}  ({100 * any_ / n:.0f}%)   both: {both}")
    if big:
        print(f"  PNe with catalogue diameter >= 10 arcsec: {sum(1 for r in big if r['iphas'] or r['vphas'])} of {len(big)} covered")
    if not host_ok:
        print("\nThe service could not be reached, so H-alpha images cannot be built from here yet.")
        return

    if args.probe:
        print("\n=== which HiPS ids answer? (tested at one covered PN per survey) ===")
        for key, ids in CANDIDATES.items():
            pn = next((r for r in rows if r[key]), None)
            if pn is None:
                print(f"  {key}: no covered PN in this sample; rerun with a larger --n")
                continue
            for hips in ids:
                img, _, note = cutout(hosts, hips, pn["ra"], pn["dec"], 60.0, 64)
                status = "NOT AVAILABLE (" + note + ")" if img is None else ("blank" if is_blank(img) else "OK")
                print(f"  {hips:36s} {status}")

    # sample full-size cutouts, preferring PNe that were faint in the DSS images
    faint = set()
    if Path(args.detectability).exists():
        with open(args.detectability, newline="") as f:
            for r in csv.DictReader(f):
                try:
                    if r["kind"] == "pn" and float(r["snr"]) < 1:
                        faint.add(r["file"].rsplit("_", 1)[0])
                except ValueError:
                    pass
    covered = [r for r in rows if r["iphas"] or r["vphas"]]
    pref = [r for r in covered if safe(r["name"]) in faint] or covered
    saved = 0
    for r in rng.sample(pref, min(args.samples, len(pref))):
        key = "iphas" if r["iphas"] else "vphas"
        img, _, _ = cutout(hosts, SURVEYS[key], r["ra"], r["dec"], 256.0, 512)
        if img is not None:
            img.save(out / f"{safe(r['name'])}_{key}_halpha.png")
            saved += 1
    tag = " (PNe that were faint in DSS)" if faint and pref is not covered else ""
    print(f"\nsaved {saved} sample H-alpha cutouts to {out}/{tag}; compare with pn_dataset/images/<name>_0.jpg")
    print("wrote halpha_coverage.csv")


if __name__ == "__main__":
    main()
