#!/usr/bin/env python3
"""
*** H-ALPHA VERSION of detectability.py ***
Measures the H-alpha band (the RED channel of the composites) by default. Use with the H-alpha config:
    python detectability_halpha.py --config config_halpha.yaml

How visible is each labelled object, really?

For every PN / mimic frame it measures the contrast of the object against its surroundings:

    signal  = mean grey level in the CENTRAL DISK of the labelled box  minus  median of a surrounding RING
    noise   = robust spread (1.4826 x MAD) of that ring
    snr     = signal / noise          contrast = signal in grey levels (0-255)

and writes detectability.csv. Point it at the evaluation (config: paths.detectability) and the reports gain a
"recall by detectability" table, which separates "the model is poor" from "the object is not in the image".

    python detectability.py                  # all object frames in the configured folders
    python detectability.py --out detectability.csv

Notes: a PN's box is ~1.15 x its catalogue diameter, so a central disk of 0.35 x box side sits inside the nebula.
For mimics (especially star-like ones) the box size is nominal, so their numbers are less meaningful: use the PN rows.
"""
import argparse
import csv

import numpy as np
from PIL import Image

from pndet_common import load_config, load_records


def object_snr(gray, box, core_frac=0.35, ring=(0.75, 1.25)):
    h, w = gray.shape
    x0, y0, x1, y1 = [float(v) for v in box]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(x1 - x0, y1 - y0)
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy)
    core = gray[r <= core_frac * side]
    ring_px = gray[(r >= ring[0] * side) & (r <= ring[1] * side)]
    if core.size < 4 or ring_px.size < 20:
        return float("nan"), float("nan")
    med = float(np.median(ring_px))
    mad = float(np.median(np.abs(ring_px - med))) * 1.4826
    signal = float(core.mean()) - med
    return signal / max(mad, 1.0), signal


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    ap.add_argument("--channel", default="r", choices=["gray", "r", "g", "b"],
                    help="which channel to measure. For H-alpha composites use r (= the H-alpha band)")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    out = args.out or cfg["paths"].get("detectability", "detectability.csv")
    records = [r for r in load_records(cfg) if r["kind"] != "background"]
    rows = []
    for i, r in enumerate(records):
        with Image.open(r["path"]) as im:
            if args.channel == "gray":
                gray = np.asarray(im.convert("L"), dtype=np.float32)
            else:
                gray = np.asarray(im.convert("RGB"), dtype=np.float32)[..., "rgb".index(args.channel)]
        snr, contrast = object_snr(gray, r["boxes"][0])
        rows.append((r["file"], r["kind"], r["subtype"], snr, contrast))
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(records)}")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "kind", "subtype", "snr", "contrast"])
        w.writerows(rows)
    print(f"wrote {out}\n")
    print(f"{'group':22s}{'n':>6s}{'snr p10':>9s}{'p25':>7s}{'median':>8s}{'p75':>7s}{'<1':>7s}{'<2':>7s}{'<4':>7s}")
    for key in ["pn", "mimic"] + sorted({r[2] for r in rows if r[1] == "mimic"}):
        v = np.array([r[3] for r in rows if (r[1] == key or r[2] == key)], float)
        v = v[~np.isnan(v)]
        if len(v):
            q = np.percentile(v, [10, 25, 50, 75])
            print(f"{key:22s}{len(v):6d}{q[0]:9.2f}{q[1]:7.2f}{q[2]:8.2f}{q[3]:7.2f}"
                  f"{np.mean(v < 1):7.2f}{np.mean(v < 2):7.2f}{np.mean(v < 4):7.2f}")
    print("\nsnr < 1 means the object is not distinguishable from its surroundings by this measure.")


if __name__ == "__main__":
    main()
