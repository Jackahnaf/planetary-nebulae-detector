#!/usr/bin/env python3
"""
QC safety net for the H-alpha frames: find frames with survey defects, say WHY, and hand them back to the
builders for a defect-aware refetch instead of shrinking the dataset.

    python qc_halpha_images.py                  # DRY RUN: report only, changes nothing
    python qc_halpha_images.py --apply          # move defective frames to <folder>/rejected/ and drop their rows,
                                                # so the builders RE-CREATE them (same file names) on the next run
    python qc_halpha_images.py --legacy         # also show what the old rule (flat 8x8 tiles > 2%) would reject

Defect categories (see halpha_defects.py):
    nodata         large black block: outside the footprint, a missing field or a chip gap
    fill           large flat block of a fill colour, e.g. (H-alpha, r, i) = (255, 0, 254) = solid magenta
    clipped_patch  rectangle flat at 0 or 255 in one or two bands: a field/chip far off the frame's level
    seam           long straight background step between two survey fields with different zero points

Output per folder:
    qc_report_<folder>.csv   one row per frame: verdict, main category, % of each category, seams, whether the
                             defect touches the frame border and whether it touches the labelled box,
                             and what the OLD rule said (legacy_flat_frac / legacy_reject)
    summary on screen        rejection rate, counts by category, and how many old-rule rejections were false alarms

Recommended loop (nothing is deleted at any point):
    python qc_halpha_images.py                     # 1. look at the numbers
    python qc_halpha_images.py --apply             # 2. set defective frames aside
    sbatch run_halpha_images.sl ; sbatch run_halpha_negatives.sl   # 3. builders re-create exactly those frames
    python qc_halpha_images.py                     # 4. should now report ~0 defective frames
"""
import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

import halpha_defects as hd


STD_HEADER = ["file", "name", "ra", "dec", "diam_arcsec", "x0", "y0", "x1", "y1", "img_size", "source", "fov_arcsec",
              "class", "subtype"]


def read_csv_rows(csv_path):
    """Read an annotations CSV defensively. Files appended to on a network disk by jobs that were killed mid-write
    can contain NUL bytes (zero-filled blocks), a damaged header or half-written lines. NULs are removed, a lost
    header is replaced by the standard one, repeated header lines are skipped, and rows with the wrong number of
    columns are dropped. Returns (header, rows as dicts, problems as a list of strings)."""
    raw = Path(csv_path).read_bytes()
    problems = []
    if b"\0" in raw:
        problems.append(f"{raw.count(bytes(1))} NUL bytes removed")
        raw = raw.replace(b"\0", b"")
    lines = [ln for ln in raw.decode("utf-8-sig", "replace").splitlines() if ln.strip()]
    recs = list(csv.reader(lines))
    if not recs:
        return list(STD_HEADER), [], problems
    if recs[0] and recs[0][0].strip() == "file":
        header, body = [h.strip() for h in recs[0]], recs[1:]
    else:
        header, body = list(STD_HEADER), recs
        problems.append("header line damaged: standard header used")
    rows, bad = [], 0
    for rec in body:
        if rec and rec[0].strip() == "file":
            continue                                      # repeated header
        if len(rec) != len(header) or not rec[0].strip().lower().endswith((".jpg", ".jpeg", ".png")):
            bad += 1
            continue
        rows.append(dict(zip(header, rec)))
    if bad:
        problems.append(f"{bad} damaged line(s) dropped")
    return header, rows, problems


def read_boxes(fdir):
    """file -> (x0, y0, x1, y1) of the labelled object, from annotations*.csv (None for negatives)."""
    boxes = {}
    for csv_path in sorted(fdir.glob("annotations*.csv")):
        for r in read_csv_rows(csv_path)[1]:
            try:
                boxes[r["file"]] = tuple(float(r[k]) for k in ("x0", "y0", "x1", "y1"))
            except (KeyError, ValueError, TypeError):
                boxes.setdefault(r.get("file", ""), None)
    return boxes


def safe_move(src, dst_dir):
    dst = dst_dir / src.name
    k = 2
    while dst.exists():                                    # never overwrite an earlier rejected copy
        dst = dst_dir / f"{src.stem}__r{k}{src.suffix}"
        k += 1
    shutil.move(str(src), str(dst))


def rewrite_csvs(fdir, gone):
    """Rewrite annotations*.csv: remove rows of `gone` frames, keep only the LAST row of a file listed twice (the
    builders append, so a re-created frame can have an old and a new row), and repair damaged files (NUL bytes,
    broken header or lines; see read_csv_rows). The old file is kept as .bak. Returns the set of files still listed."""
    listed = set()
    for csv_path in sorted(fdir.glob("annotations*.csv")):
        header, rows, problems = read_csv_rows(csv_path)
        last = {}
        for r in rows:
            last.pop(r["file"], None)                     # re-insert so the order follows the last occurrence
            last[r["file"]] = r
        keep = [r for k, r in last.items() if k not in gone]
        listed |= {r["file"] for r in keep}
        if len(keep) == len(rows) and not problems:
            continue
        shutil.copy(csv_path, str(csv_path) + ".bak")
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=header, lineterminator="\n", extrasaction="ignore")
            w.writeheader()
            w.writerows(keep)
        note = f"; repaired: {', '.join(problems)}" if problems else ""
        print(f"    {csv_path.name}: {len(rows)} -> {len(keep)} rows (backup: {csv_path.name}.bak){note}")
    return listed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folders", nargs="+", default=["pn_dataset_ha", "mimic_dataset_ha", "negative_dataset_ha"])
    ap.add_argument("--max-frac", type=float, default=hd.DEFAULT_MAX_BAD_FRAC,
                    help="defective if more than this fraction of pixels is nodata / fill / clipped patch "
                         "(default 0.005, same as the builders)")
    ap.add_argument("--max-seams", type=int, default=hd.DEFAULT_MAX_SEAMS,
                    help="defective if the frame has more background seams than this (default 0)")
    ap.add_argument("--no-seams", action="store_true", help="ignore seams (only report / act on flat blocks)")
    ap.add_argument("--legacy", action="store_true",
                    help="also print the frames the OLD rule (all-band flat 8x8 tiles > --legacy-frac) rejects")
    ap.add_argument("--legacy-frac", type=float, default=0.02)
    ap.add_argument("--apply", action="store_true", help="move defective frames aside and rewrite the CSVs")
    ap.add_argument("--report-dir", default=".", help="where qc_report_<folder>.csv files are written")
    args = ap.parse_args()

    grand = Counter()
    for folder in args.folders:
        fdir = Path(folder)
        if not (fdir / "images").is_dir():
            print(f"{folder}: no images/ folder, skipped")
            continue
        boxes = read_boxes(fdir)
        files = [p for p in sorted((fdir / "images").iterdir()) if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        rows, bad = [], {}
        cats, legacy_bad, legacy_false = Counter(), 0, 0
        on_box = border = 0
        for i, p in enumerate(files, 1):
            with Image.open(p) as im:
                a = np.asarray(im.convert("RGB"))
            box = boxes.get(p.name)
            rep = hd.find_defects([a[..., 0], a[..., 1], a[..., 2]], target_box=box, check_seams=not args.no_seams)
            defective = hd.is_defective(rep, args.max_frac, args.max_seams)
            legacy = rep["flat_frac_legacy"] > args.legacy_frac
            legacy_bad += legacy
            legacy_false += legacy and not defective
            cat = hd.main_category(rep) if defective else "clean"
            hits_box = hd.box_overlap(rep, box) if defective else False
            if defective:
                bad[p.name] = rep
                cats[cat] += 1
                on_box += hits_box
                border += rep["touches_border"]
            rows.append([p.name, "defective" if defective else "ok", cat,
                         *(round(100 * rep["frac_" + c], 2) for c in ("nodata", "fill", "clipped_patch")),
                         rep["n_seams"], ",".join(sorted({s["band"] for s in rep["seams"]})), rep.get("n_lines", 0),
                         int(rep["touches_border"]), int(hits_box),
                         round(100 * rep["flat_frac_legacy"], 2), int(legacy)])
            if i % 500 == 0:
                print(f"  {folder}: {i}/{len(files)} checked")

        report = Path(args.report_dir) / f"qc_report_{fdir.name}.csv"
        with open(report, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["file", "verdict", "main_category", "pct_nodata", "pct_fill", "pct_clipped_patch",
                        "n_seams", "seam_bands", "n_lines", "touches_border", "touches_box", "legacy_flat_pct",
                        "legacy_reject"])
            w.writerows(rows)

        n = len(files)
        print(f"\n{folder}: {len(bad)} of {n} frames defective ({100 * len(bad) / max(n, 1):.1f}%)   -> {report}")
        for c in ("nodata", "fill", "clipped_patch", "seam", "line"):
            if cats[c]:
                print(f"    {c:<14s} {cats[c]:6d}")
        if bad:
            print(f"    touching the frame border: {border}   touching the labelled box: {on_box}")
        print(f"    old rule (flat tiles > {args.legacy_frac:.0%}): {legacy_bad} frames, of which {legacy_false} "
              f"look clean to the new check (JPEG-flattened dark sky, small saturated cores)")
        if args.legacy:
            for r in rows:
                if r[-1] and r[1] == "ok":
                    print(f"        old-rule-only: {r[0]}  ({r[-2]}% flat tiles)")
        for name, rep in sorted(bad.items(), key=lambda kv: -kv[1]["bad_frac"])[:8]:
            print(f"    e.g. {name}: {hd.describe(rep)}")
        grand.update(frames=n, defective=len(bad), legacy=legacy_bad)

        if args.apply and bad:
            for sub in ("images", "labels", "preview"):
                (fdir / "rejected" / sub).mkdir(parents=True, exist_ok=True)
            for name in bad:
                stem = Path(name).stem
                for sub, ext in (("images", Path(name).suffix), ("labels", ".txt"), ("preview", Path(name).suffix)):
                    src = fdir / sub / (stem + ext)
                    if src.exists():
                        safe_move(src, fdir / "rejected" / sub)
            with open(fdir / "rejected" / "to_refetch.txt", "a") as f:
                f.write("".join(f"{name}\n" for name in sorted(bad)))
        if args.apply:
            # Drop rows of frames that are no longer in images/ (this run, or an earlier run that was interrupted
            # after moving the files). Frames that the builder has re-created are in images/ again and are kept.
            gone = set(bad)
            tr = fdir / "rejected" / "to_refetch.txt"
            if tr.exists():
                gone |= {x.strip() for x in tr.read_text().splitlines() if x.strip()}
            gone = {n for n in gone if not (fdir / "images" / n).exists()}
            listed = rewrite_csvs(fdir, gone)
            # images with no annotation row (their row was lost in a damaged CSV): set aside so the builders
            # re-create them WITH a row (the builders skip any image that already exists)
            orphans = [p for p in sorted((fdir / "images").iterdir())
                       if p.suffix.lower() in (".jpg", ".jpeg", ".png") and p.name not in listed]
            if orphans:
                for sub in ("images", "labels", "preview"):
                    (fdir / "rejected" / sub).mkdir(parents=True, exist_ok=True)
                for p in orphans:
                    for sub, ext in (("images", p.suffix), ("labels", ".txt"), ("preview", p.suffix)):
                        src = fdir / sub / (p.stem + ext)
                        if src.exists():
                            safe_move(src, fdir / "rejected" / sub)
                print(f"    {len(orphans)} image(s) had no annotation row: set aside so the builders re-create them")
            n_img = sum(1 for p in (fdir / "images").iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
            print(f"    now: {n_img} images, {len(listed - set(o.name for o in orphans))} annotation rows")

    print(f"\nTOTAL: {grand['defective']} of {grand['frames']} frames defective "
          f"({100 * grand['defective'] / max(grand['frames'], 1):.1f}%); the old rule would reject {grand['legacy']}.")
    if not args.apply:
        print("DRY RUN: nothing moved. Re-run with --apply, then re-run the builders to re-create these frames "
              "with the defect-aware fetch (they reuse the same file names, so the dataset keeps its size).")
    else:
        print("Defective frames moved to <folder>/rejected/. Now re-run run_halpha_images.sl and "
              "run_halpha_negatives.sl: they skip every frame that is still there and re-create the missing ones.")


if __name__ == "__main__":
    main()
