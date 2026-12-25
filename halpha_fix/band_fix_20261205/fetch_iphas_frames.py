#!/usr/bin/env python3
"""
Build the download list of IPHAS raw frames needed by the catalogue (true PNe + mimics), so only those are fetched
(not all 1.6 TB).

    python fetch_iphas_frames.py --table iphas-images.txt --pn hash_true_pne.csv --mimic mimic_catalog_ha.csv \
        --per-band 3 --out iphas_urls.txt

For every object and every band (halpha, r, i) it takes the --per-band frames whose CCD centre is closest, as long
as the object lies within CCD_RADIUS_DEG of the centre (a circle that contains the whole 2048x4096 px CCD, so no
frame that could hold the object is missed; it over-selects a bit). Objects missing any band are dropped.
Frames with in_dr2 == false or qcgrade D are skipped unless --all-grades is given.

Table: the iphas-images.txt format ('| url | ra | dec | band | fieldid | in_dr2 | qcgrade |') or a FITS table
with columns url, ra, dec, band (in_dr2 and qcgrade optional) (needs astropy; e.g. igaps-images.fits.gz).
Writes --out (one URL per line, UCL mirror host) and <out>.objects.csv (frames per object).
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np

UCL = "http://www.star.ucl.ac.uk/IGAPS/data/images"
OLD_HOSTS = ("http://www.iphas.org/data/images", "https://www.iphas.org/data/images",
             "http://www.igapsimages.org/data/images", "https://www.igapsimages.org/data/images")
CCD_RADIUS_DEG = 0.5 * math.hypot(2048, 4096) * 0.333 / 3600.0 * 1.03        # ~0.218 deg
BANDS = ("halpha", "r", "i")
# Band labels differ between tables: the IPHAS table says halpha/r/i, the IGAPS table labels the IPHAS r filter 'rI'
# (UVEX frames are 'g', 'rU', 'URGO' and are NOT used: a different filter).
BAND_ALIASES = {"halpha": "halpha", "ha": "halpha", "h-alpha": "halpha", "r": "r", "ri": "r", "r_i": "r", "i": "i"}
RA_C, DEC_C, DIAM_C = (["DRAJ2000", "RAJ2000", "RA", "ra"], ["DDECJ2000", "DECJ2000", "DEC", "Dec", "dec"],
                       ["MajDiam", "majdiam", "MajDiam_arcsec", "Diam", "diam", "Size"])


def read_table(path):
    p = str(path)
    if p.endswith((".fits", ".fits.gz")):
        from astropy.io import fits
        d = fits.getdata(p, 1)
        cols = {c.lower(): c for c in d.columns.names}
        print("FITS table columns:", ", ".join(d.columns.names))
        need = [k for k in ("url", "ra", "dec", "band") if k not in cols]
        if need:
            raise SystemExit(f"table has no column(s) {need}; columns are {list(cols)}")
        n = len(d)
        # in_dr2 / qcgrade may be absent (the IGAPS table): then every frame counts as usable
        in_dr2 = [bool(x) for x in d[cols["in_dr2"]]] if "in_dr2" in cols else [True] * n
        grade = [str(x).strip() for x in d[cols["qcgrade"]]] if "qcgrade" in cols else ["?"] * n
        dec_str = lambda x: x.decode().strip() if isinstance(x, bytes) else str(x).strip()
        return dict(url=[dec_str(x) for x in d[cols["url"]]], ra=np.asarray(d[cols["ra"]], float),
                    dec=np.asarray(d[cols["dec"]], float), band=[dec_str(x).lower() for x in d[cols["band"]]],
                    in_dr2=in_dr2, grade=grade)
    out = dict(url=[], ra=[], dec=[], band=[], in_dr2=[], grade=[])
    with open(p) as f:
        for line in f:
            if not line.startswith("|"):
                continue
            c = [x.strip() for x in line.strip().strip("|").split("|")]
            if len(c) < 7 or c[0] == "url" or set(c[0]) <= set("-+"):
                continue
            try:
                ra, dec = float(c[1]), float(c[2])
            except ValueError:
                continue
            out["url"].append(c[0]); out["ra"].append(ra); out["dec"].append(dec); out["band"].append(c[3].lower())
            out["in_dr2"].append(c[5].lower() == "true"); out["grade"].append(c[6])
    out["ra"], out["dec"] = np.array(out["ra"]), np.array(out["dec"])
    return out


def read_objects(path, kind):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    cols = list(rows[0].keys()) if rows else []
    pick = lambda cands: next((c for c in cands if c in cols), None)
    cr, cd, cn = pick(RA_C), pick(DEC_C), pick(["Name", "name", "PNG", "idPNMain"])
    out = []
    for i, r in enumerate(rows):
        try:
            out.append((r.get(cn) or f"{kind}{i}", kind, float(r[cr]), float(r[cd])))
        except (TypeError, ValueError, KeyError):
            pass
    return out


def sep_deg(ra0, dec0, ra, dec):
    r0, d0, r, d = map(np.radians, (ra0, dec0, ra, dec))
    c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(r0 - r)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", required=True)
    ap.add_argument("--pn", default="hash_true_pne.csv")
    ap.add_argument("--mimic", default="mimic_catalog_ha.csv")
    ap.add_argument("--per-band", type=int, default=3)
    ap.add_argument("--all-grades", action="store_true", help="also use in_dr2 false / grade D frames")
    ap.add_argument("--out", default="iphas_urls.txt")
    a = ap.parse_args()

    t = read_table(a.table)
    keep = np.array([a.all_grades or (d and g != "D") for d, g in zip(t["in_dr2"], t["grade"])])
    print(f"table: {len(t['url'])} frames, {int(keep.sum())} usable")
    from collections import Counter
    print("band labels in the table:", dict(Counter(t["band"]).most_common(12)))
    band = np.array([BAND_ALIASES.get(b.strip().lower(), "other") for b in t["band"]])
    sel = {b: np.nonzero(keep & (band == b))[0] for b in BANDS}
    for b in BANDS:
        print(f"  {b}: {len(sel[b])} usable frames")
        if not len(sel[b]):
            raise SystemExit(f"no usable '{b}' frames in the table")
    objs = []
    for path, kind in ((a.pn, "pn"), (a.mimic, "mimic")):
        if Path(path).exists():
            objs += read_objects(path, kind)
    urls, rows, dropped = {}, [], 0
    for name, kind, ra, dec in objs:
        picked = {}
        for b in BANDS:
            idx = sel[b]
            s = sep_deg(ra, dec, t["ra"][idx], t["dec"][idx])
            near = np.nonzero(s <= CCD_RADIUS_DEG)[0]
            if not len(near):
                break
            near = near[np.argsort(s[near])][:a.per_band]
            picked[b] = [idx[k] for k in near]
        else:
            fr = [i for b in BANDS for i in picked[b]]
            for i in fr:
                u = t["url"][i]
                for h in OLD_HOSTS:
                    u = u.replace(h, UCL)
                urls[u] = i
            rows.append([name, kind, ra, dec, len(fr)])
            continue
        dropped += 1
    n_pn = sum(1 for r in rows if r[1] == "pn")
    print(f"objects with frames in all 3 bands: {len(rows)} of {len(objs)} (pn {n_pn}); dropped {dropped}")
    print(f"frames to download: {len(urls)}  (~{len(urls) * 6 / 1000:.1f} GB at about 6 MB each)")
    Path(a.out).write_text("\n".join(sorted(urls)) + ("\n" if urls else ""))
    with open(f"{a.out}.objects.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["name", "kind", "ra", "dec", "n_candidate_frames"])
        w.writerows(rows)
    print(f"wrote {a.out} and {a.out}.objects.csv")


if __name__ == "__main__":
    main()
