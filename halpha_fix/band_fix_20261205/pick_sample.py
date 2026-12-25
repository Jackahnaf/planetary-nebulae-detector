#!/usr/bin/env python3
"""
Pick a small sample of IPHAS fields for the raw-frame coverage check: the fields (halpha + r + i, all usable) that
contain the most catalogue PNe. Writes urls.txt for wget.

    python pick_sample.py --table iphas-images.txt --pn hash_true_pne.csv --fields 3 --out urls.txt

Uses only frames with in_dr2 == true and qcgrade != D. The frame centre is the CCD centre; a PN counts as inside
a frame if it is within --radius degrees of the centre (default 0.2; the real test is raw_coverage_check.py).
"""
import argparse
import csv
import math
from collections import defaultdict

UCL = "http://www.star.ucl.ac.uk/IGAPS/data/images"


def read_table(path):
    rows = []
    with open(path) as f:
        for line in f:
            if not line.startswith("|"):
                continue
            c = [x.strip() for x in line.strip().strip("|").split("|")]
            if len(c) < 7 or c[0] == "url" or set(c[0]) <= set("-+"):
                continue
            try:
                rows.append(dict(url=c[0], ra=float(c[1]), dec=float(c[2]), band=c[3], field=c[4],
                                 in_dr2=c[5].lower() == "true", grade=c[6]))
            except ValueError:
                continue
    return rows


def read_pn(path):
    out = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                out.append((float(r["DRAJ2000"]), float(r["DDECJ2000"])))
            except (KeyError, ValueError):
                pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="iphas-images.txt")
    ap.add_argument("--pn", default="hash_true_pne.csv")
    ap.add_argument("--fields", type=int, default=3)
    ap.add_argument("--radius", type=float, default=0.2)
    ap.add_argument("--out", default="urls.txt")
    a = ap.parse_args()
    rows = [r for r in read_table(a.table) if r["in_dr2"] and r["grade"] != "D"]
    pn = read_pn(a.pn)
    print(f"{len(rows)} usable frames, {len(pn)} PNe")
    by_field = defaultdict(list)
    for r in rows:
        by_field[r["field"]].append(r)
    scored = []
    for fid, fr in by_field.items():
        if {r["band"] for r in fr} < {"halpha", "r", "i"}:
            continue
        ha = [r for r in fr if r["band"] == "halpha"]
        n = 0
        for ra, dec in pn:
            for r in ha:
                dx = (ra - r["ra"] + 180) % 360 - 180
                if math.hypot(dx * math.cos(math.radians(dec)), dec - r["dec"]) <= a.radius:
                    n += 1
                    break
        scored.append((n, fid, len(fr)))
    scored.sort(reverse=True)
    for n, fid, nf in scored[:8]:
        print(f"  field {fid}: {nf} frames, {n} PNe near an H-alpha CCD")
    best = [fid for n, fid, _ in scored[:a.fields] if n > 0]
    urls = [r["url"].replace("http://www.iphas.org/data/images", UCL).replace("https://www.iphas.org/data/images", UCL)
            for fid in best for r in by_field[fid]]
    with open(a.out, "w") as f:
        f.write("\n".join(urls) + ("\n" if urls else ""))
    print(f"wrote {len(urls)} URLs from fields {best} to {a.out}")


if __name__ == "__main__":
    main()
