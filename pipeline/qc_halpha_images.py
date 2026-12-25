#!/usr/bin/env python3
"""
Find (and optionally remove) H-alpha frames that run off the edge of the survey.

Such frames contain a flat rectangle of fill colour (for example (H-alpha, r, i) = (255, 0, 254), which shows as
solid magenta), so the model could learn "magenta = no PN" or see a nebula that was never imaged.

    python qc_halpha_images.py                 # DRY RUN: report only, changes nothing
    python qc_halpha_images.py --apply         # move bad frames to <folder>/rejected/ and drop their annotation rows

With --apply, each folder's annotations*.csv is rewritten without the rejected rows (the old file is kept as .bak),
and the image, label and preview files move to <folder>/rejected/{images,labels,preview}. Nothing is deleted.
Frames are judged with the same rule the builder now uses (fraction of 8x8 tiles that are flat in all three bands).
"""
import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from build_pn_dataset_halpha import uncovered_fraction


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folders", nargs="+", default=["pn_dataset_ha", "mimic_dataset_ha", "negative_dataset_ha"])
    ap.add_argument("--max-frac", type=float, default=0.02, help="reject if more than this fraction of tiles is flat")
    ap.add_argument("--apply", action="store_true", help="actually move files and rewrite the CSVs")
    args = ap.parse_args()

    total_bad = 0
    for folder in args.folders:
        fdir = Path(folder)
        if not (fdir / "images").is_dir():
            print(f"{folder}: no images/ folder, skipped")
            continue
        bad = {}
        files = sorted((fdir / "images").iterdir())
        for p in files:
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            with Image.open(p) as im:
                a = np.asarray(im.convert("RGB"))
            frac = uncovered_fraction([a[..., 0], a[..., 1], a[..., 2]])
            if frac > args.max_frac:
                bad[p.name] = frac
        print(f"\n{folder}: {len(bad)} of {len(files)} frames have an uncovered region (> {args.max_frac:.0%} of tiles)")
        for name, frac in sorted(bad.items(), key=lambda kv: -kv[1])[:8]:
            print(f"    {name}  ({100 * frac:.0f}% flat)")
        total_bad += len(bad)
        if not (args.apply and bad):
            continue
        for sub in ("images", "labels", "preview"):
            (fdir / "rejected" / sub).mkdir(parents=True, exist_ok=True)
        for name in bad:
            stem = Path(name).stem
            for sub, ext in (("images", Path(name).suffix), ("labels", ".txt"), ("preview", Path(name).suffix)):
                src = fdir / sub / (stem + ext)
                if src.exists():
                    shutil.move(str(src), str(fdir / "rejected" / sub / src.name))
        for csv_path in sorted(fdir.glob("annotations*.csv")):
            with open(csv_path, newline="") as f:
                rows = list(csv.DictReader(f))
                header = rows[0].keys() if rows else []
            keep = [r for r in rows if r["file"] not in bad]
            shutil.copy(csv_path, str(csv_path) + ".bak")
            with open(csv_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(header), lineterminator="\n")
                w.writeheader()
                w.writerows(keep)
            print(f"    {csv_path.name}: {len(rows)} -> {len(keep)} rows (backup: {csv_path.name}.bak)")
    if not args.apply:
        print(f"\nDRY RUN: {total_bad} frames would be moved. Re-run with --apply to do it.")
    else:
        print(f"\nmoved {total_bad} frames to rejected/ folders.")


if __name__ == "__main__":
    main()
