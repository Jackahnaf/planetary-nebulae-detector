#!/usr/bin/env python3
"""
One-minute live check of the H-alpha fetch on the cluster (it needs the internet, so it could not be run when
this code was written). Run it once before the big jobs:

    python ha_fetch_selftest.py                         # 4 objects from halpha_coverage.csv
    python ha_fetch_selftest.py --ra 292.53875 --dec 19.35806 --fov 256
    python ha_fetch_selftest.py --download-mocs mocs    # optional: coverage maps for --moc-dir mocs

For each position it fetches the three bands both as JPEG (what the dataset uses now) and as FITS, and prints
  * whether the FITS image has the same orientation as the JPEG (it must, for --fetch-format fits),
  * how close our local contrast cut is to the server's (mean |difference| in 0-255 grey levels),
  * the defect report for the frame,
and writes selftest_out/<name>_{jpg,fits,mask}.png to look at.
Verdicts: "FITS OK" -> --fetch-format fits is safe. Otherwise stay with the default --fetch-format jpg
(the recovery logic works with both).
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import requests
from PIL import Image

import build_pn_dataset_halpha as bpd
import halpha_defects as hd

MOCSERVER = "https://alasky.cds.unistra.fr/MocServer/query"


def download_mocs(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for bands in bpd.HALPHA_BANDS.values():
        for hips in bands:
            path = out / (hips.replace("/", "_") + ".fits")
            try:
                r = requests.get(MOCSERVER, params={"ID": hips, "get": "moc", "fmt": "fits"}, timeout=120)
                if r.status_code == 200 and r.content[:6] == b"SIMPLE":
                    path.write_bytes(r.content)
                    print(f"  {hips}: saved {path} ({len(r.content) / 1e3:.0f} kB)")
                else:
                    print(f"  {hips}: HTTP {r.status_code}, not a FITS MOC; skipped")
            except requests.RequestException as e:
                print(f"  {hips}: {e}")
    print("Use with:  --moc-dir", out, "(needs: pip install mocpy)")


def corr(a, b):
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (np.sqrt((a @ a) * (b @ b)) + 1e-12))


def check(name, ra, dec, fov, size, outdir):
    order = bpd.halpha_survey_order(ra, dec)
    if not order:
        print(f"{name}: outside IPHAS / VPHAS+")
        return None
    key = order[0]
    jpg, fits, nan = [], [], None
    for hips in bpd.HALPHA_BANDS[key]:
        jpg.append(bpd._hips_band(hips, ra, dec, fov, size, 60, "jpg")[0])
        try:
            u, m = bpd._hips_band(hips, ra, dec, fov, size, 60, "fits")
            fits.append(u)
            nan = m if nan is None else (nan | m)
        except bpd.NoImage as e:
            print(f"  {hips}: FITS not available ({e})")
    rep = hd.find_defects(jpg)
    print(f"\n{name} ({key}, fov {fov:.0f}\"): JPEG frame -> {hd.describe(rep)}")
    Image.merge("RGB", [Image.fromarray(a) for a in jpg]).save(outdir / f"{name}_jpg.png")
    Image.fromarray((rep["mask"] * 255).astype(np.uint8)).save(outdir / f"{name}_mask.png")
    if len(fits) != 3:
        return False
    same = [corr(f, j) for f, j in zip(fits, jpg)]
    flip = [corr(np.flipud(f), j) for f, j in zip(fits, jpg)]
    mad = [float(np.mean(np.abs(f.astype(int) - j.astype(int)))) for f, j in zip(fits, jpg)]
    Image.merge("RGB", [Image.fromarray(a) for a in fits]).save(outdir / f"{name}_fits.png")
    print(f"  orientation: corr(as read)={np.round(same, 3)}  corr(flipped)={np.round(flip, 3)}")
    print(f"  local cut vs server cut: mean |diff| = {np.round(mad, 1)} grey levels; no-data pixels "
          f"{100 * nan.mean():.2f}%")
    rep2 = hd.find_defects(fits, nanmask=nan)
    print(f"  FITS frame -> {hd.describe(rep2)}")
    ok = min(same) > 0.9 and min(same) > max(flip) and max(mad) < 8
    print("  FITS OK" if ok else "  FITS differs from JPEG: keep --fetch-format jpg")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coverage", default="halpha_coverage.csv")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--ra", type=float)
    ap.add_argument("--dec", type=float)
    ap.add_argument("--fov", type=float, default=256.0, help="arcsec")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--out", default="selftest_out")
    ap.add_argument("--download-mocs", metavar="DIR")
    args = ap.parse_args()
    if args.download_mocs:
        download_mocs(args.download_mocs)
        return
    outdir = Path(args.out)
    outdir.mkdir(exist_ok=True)
    targets = []
    if args.ra is not None:
        targets.append(("target", args.ra, args.dec))
    elif Path(args.coverage).exists():
        with open(args.coverage, newline="") as f:
            for r in csv.DictReader(f):
                if r.get("iphas") == "1" or r.get("vphas") == "1":
                    targets.append((r["name"], float(r["ra"]), float(r["dec"])))
        targets = targets[: args.n]
    else:
        targets = [("IPHASX_J193009", 292.53875, 19.35806), ("M_1-22", 263.79266, -18.57234)]
    res = [check(n, ra, dec, args.fov, args.size, outdir) for n, ra, dec in targets]
    print(f"\nFITS usable for {sum(bool(r) for r in res)} of {len(res)} test frames; images in {outdir}/")


if __name__ == "__main__":
    main()
