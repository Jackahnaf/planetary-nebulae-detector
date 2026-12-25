#!/usr/bin/env python3
"""
Look at what the QC flagged, so you can judge the seam rule with your own eyes before running --apply.
Makes one PNG per request: random frames, flagged pixels tinted red, file name + reason under each tile.

    python qc_contact_sheet.py --folder pn_dataset_ha --report qc_report_pn_dataset_ha.csv --which seam      --n 20
    python qc_contact_sheet.py --folder pn_dataset_ha --report qc_report_pn_dataset_ha.csv --which ok        --n 20
    python qc_contact_sheet.py --folder pn_dataset_ha --report qc_report_pn_dataset_ha.csv --which legacy_only --n 20

--which: seam | nodata | fill | clipped_patch   frames the new check flagged for that main reason
         ok                                      frames it passed (are any of these actually bad?)
         legacy_only                             frames the OLD rule flagged but the new check passes
Open the PNG (scp it to your Mac). Good flags show a real step / edge / block; bad flags show normal sky.
"""
import argparse
import csv
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import halpha_defects as hd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--which", default="seam")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--cols", type=int, default=5)
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.report, newline="")))
    if args.which == "ok":
        pick = [r for r in rows if r["verdict"] == "ok"]
    elif args.which == "legacy_only":
        pick = [r for r in rows if r["verdict"] == "ok" and r["legacy_reject"] == "1"]
    else:
        pick = [r for r in rows if r["verdict"] == "defective" and r["main_category"] == args.which]
    random.Random(args.seed).shuffle(pick)
    pick = pick[: args.n]
    if not pick:
        raise SystemExit(f"no frames for --which {args.which}")

    T, lab = args.tile, 28
    cols = min(args.cols, len(pick))
    rws = math.ceil(len(pick) / cols)
    sheet = Image.new("RGB", (cols * T, rws * (T + lab)), (30, 30, 30))
    d = ImageDraw.Draw(sheet)
    for i, r in enumerate(pick):
        im = Image.open(Path(args.folder) / "images" / r["file"]).convert("RGB")
        a = np.asarray(im)
        rep = hd.find_defects([a[..., 0], a[..., 1], a[..., 2]])
        a = a.copy()
        m = rep["mask"]
        a[m] = (0.5 * a[m] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)   # flagged pixels tinted red
        tile = Image.fromarray(a).resize((T, T), Image.NEAREST)
        x, y = (i % cols) * T, (i // cols) * (T + lab)
        sheet.paste(tile, (x, y))
        d.text((x + 3, y + T + 2), r["file"][:42], fill=(255, 255, 255))
        d.text((x + 3, y + T + 14), f"{r['main_category']} seams={r['n_seams']} {r['seam_bands']}", fill=(200, 200, 120))
    out = args.out or f"contact_{Path(args.folder).name}_{args.which}.png"
    sheet.save(out)
    print(f"{len(pick)} frames -> {out}")


if __name__ == "__main__":
    main()
