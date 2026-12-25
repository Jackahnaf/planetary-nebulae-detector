#!/usr/bin/env python3
"""
RAW-FRAME cutouts for the H-alpha datasets (the approach of Sun et al. 2023, arXiv:2311.02607).

Instead of asking CDS for a stitched sky mosaic (hips2fits), each cutout is taken from ONE raw survey CCD image:
  * a 512x512 tile is only used if it lies entirely inside a single CCD of a single frame, so no tile crosses a
    chip gap, a field boundary or the survey edge (the defects that the mosaic had);
  * the H-alpha, r and i bands each come from their own frame, and every band is sampled through its own WCS
    at the SAME sky grid, which removes the pointing offsets between bands (the paper's "reproject" step);
  * the stretch is zscale (the paper's choice), computed per band on the tile.

The output is the same thing the rest of the pipeline already consumes: three uint8 arrays (H-alpha, r, i) on a
TAN grid centred on (ra_c, dec_c), with the same geometry as build_pn_dataset_halpha.plan_cutout. So labels, boxes,
the defect check, the recovery logic and the QC all work unchanged.

Requires astropy (for FITS and WCS). Does NOT support SIP distortion, which is checked and refused with a message.

Inputs
------
1. A frame index, built once from your downloaded raw frames:
       python raw_frames.py index --folder raw_frames --out raw_index.csv
   It reads the header of every image HDU (one row per CCD extension) and writes:
       file, hdu, band, nx, ny, ra0, dec0, radius_deg, pixscale_arcsec
   band is taken from the FILTER header keyword or the file name (see BAND_PATTERNS). Check the counts it prints.
2. build_pn_dataset_halpha.py / make_negatives_halpha.py with  --raw-index raw_index.csv  (see README).
"""
import argparse
import csv
import math
import re
from collections import OrderedDict
from pathlib import Path

import numpy as np

try:
    from astropy.io import fits
    from astropy.visualization import ZScaleInterval
    from astropy.wcs import WCS
except ImportError as e:                                       # pragma: no cover
    raise ImportError("raw_frames.py needs astropy (pip install astropy; it is in most conda envs)") from e

BANDS = ("halpha", "r", "i")                                   # channel order of the output: R, G, B
BAND_PATTERNS = [                                              # first match wins; checked against FILTER then file name
    ("halpha", re.compile(r"(halpha|ha|h-?alpha|6563|ha_?\d)", re.I)),
    ("r", re.compile(r"(^|[^a-z])r([^a-z]|$)", re.I)),
    ("i", re.compile(r"(^|[^a-z])i([^a-z]|$)", re.I)),
]
MAX_OPEN = 12                                                  # open FITS files kept at once


# ---------------------------------------------------------------------------------------------
# Tangent-plane geometry (vectorised; same conventions as build_pn_dataset_halpha.py)
# ---------------------------------------------------------------------------------------------
def radec_to_tan(ra, dec, ra0, dec0):
    """(ra, dec) in degrees -> tangent-plane offsets (xi = east, eta = north) in radians."""
    ra, dec = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float))
    ra0, dec0 = math.radians(ra0), math.radians(dec0)
    dra = ra - ra0
    cosc = math.sin(dec0) * np.sin(dec) + math.cos(dec0) * np.cos(dec) * np.cos(dra)
    xi = np.cos(dec) * np.sin(dra) / cosc
    eta = (math.cos(dec0) * np.sin(dec) - math.sin(dec0) * np.cos(dec) * np.cos(dra)) / cosc
    return xi, eta


def tan_to_radec(xi, eta, ra0, dec0):
    """Tangent-plane offsets (radians) -> (ra, dec) in degrees."""
    xi, eta = np.asarray(xi, float), np.asarray(eta, float)
    ra0, dec0 = math.radians(ra0), math.radians(dec0)
    rho = np.hypot(xi, eta)
    rho = np.where(rho == 0, 1e-30, rho)
    c = np.arctan(rho)
    dec = np.arcsin(np.cos(c) * math.sin(dec0) + eta * np.sin(c) * math.cos(dec0) / rho)
    ra = ra0 + np.arctan2(xi * np.sin(c), rho * math.cos(dec0) * np.cos(c) - eta * math.sin(dec0) * np.sin(c))
    return np.degrees(ra) % 360.0, np.degrees(dec)


def output_grid_radec(ra_c, dec_c, fov_arcsec, size):
    """RA/Dec of every output pixel (x = column, y = row), north up, east left, same as sky_to_pixel()."""
    s = math.radians(fov_arcsec / size / 3600.0)
    x, y = np.meshgrid(np.arange(size, dtype=float), np.arange(size, dtype=float))
    xi = (size / 2.0 - x) * s
    eta = (size / 2.0 - y) * s
    return tan_to_radec(xi, eta, ra_c, dec_c)


# ---------------------------------------------------------------------------------------------
# Frame index
# ---------------------------------------------------------------------------------------------
def _band_of(header, name):
    filt = str(header.get("FILTER", header.get("FILTER1", ""))).strip()
    for text in (filt, Path(name).stem):
        for band, pat in BAND_PATTERNS:
            if text and pat.search(text):
                return band
    return None


def _pixscale_arcsec(header):
    if "CD1_1" in header:
        cd = np.array([[header["CD1_1"], header.get("CD1_2", 0.0)], [header.get("CD2_1", 0.0), header["CD2_2"]]])
    elif "CDELT1" in header:
        pc = np.array([[header.get("PC1_1", 1.0), header.get("PC1_2", 0.0)],
                       [header.get("PC2_1", 0.0), header.get("PC2_2", 1.0)]])
        cd = pc * np.array([[header["CDELT1"], header["CDELT1"]], [header["CDELT2"], header["CDELT2"]]])
    else:
        raise ValueError("no CD matrix or CDELT in header")
    return 3600.0 * math.sqrt(abs(np.linalg.det(cd)))


def index_folder(folder, out_csv):
    """Walk a folder of raw FITS files and write one row per image HDU with a TAN WCS."""
    rows, skipped = [], []
    files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in (".fits", ".fit", ".fz"))
    for p in files:
        try:
            with fits.open(p, memmap=True) as hdul:
                for k, hdu in enumerate(hdul):
                    if not isinstance(hdu, (fits.PrimaryHDU, fits.ImageHDU)) or hdu.data is None or hdu.data.ndim != 2:
                        continue
                    h = hdu.header
                    if "SIP" in str(h.get("CTYPE1", "")) or any(key.startswith("A_ORDER") for key in h):
                        skipped.append((p.name, k, "SIP distortion (not supported)"))
                        continue
                    proj = str(h.get("CTYPE1", ""))[-3:].upper()
                    if proj not in ("TAN", "ZPN", "SIN", "ARC", "STG", "ZEA"):   # astropy's WCS handles all of these
                        skipped.append((p.name, k, f"CTYPE1={h.get('CTYPE1')} (projection not supported)"))
                        continue
                    band = _band_of(h, p.name)
                    if band is None:
                        skipped.append((p.name, k, "band not recognised (set FILTER or rename)"))
                        continue
                    nx, ny = h["NAXIS1"], h["NAXIS2"]
                    w = WCS(h)
                    ra0, dec0 = w.wcs.crval
                    ps = _pixscale_arcsec(h)
                    radius = 0.5 * math.hypot(nx, ny) * ps / 3600.0
                    rows.append([str(p), k, band, nx, ny, f"{ra0:.6f}", f"{dec0:.6f}", f"{radius:.5f}", f"{ps:.4f}"])
        except OSError as e:
            skipped.append((p.name, -1, f"unreadable: {e}"))
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["file", "hdu", "band", "nx", "ny", "ra0", "dec0", "radius_deg", "pixscale_arcsec"])
        w.writerows(rows)
    counts = {b: sum(1 for r in rows if r[2] == b) for b in BANDS}
    print(f"indexed {len(rows)} image HDUs -> {out_csv}: {counts}")
    for name, k, why in skipped[:20]:
        print(f"  skipped {name} hdu {k}: {why}")
    if len(skipped) > 20:
        print(f"  ... {len(skipped) - 20} more skipped")
    return rows


# ---------------------------------------------------------------------------------------------
# Cutouts
# ---------------------------------------------------------------------------------------------
class RawIndex:
    def __init__(self, csv_path, margin=8, max_nodata=0.002, size=512):
        with open(csv_path, newline="") as f:
            self.rows = list(csv.DictReader(f))
        self.margin, self.max_nodata, self.size = margin, max_nodata, size
        self.by_band = {b: [r for r in self.rows if r["band"] == b] for b in BANDS}
        for b in BANDS:
            if not self.by_band[b]:
                raise ValueError(f"raw index has no '{b}' frames: check the band names in {csv_path}")
            arr = self.by_band[b]
            self.by_band[b] = dict(
                ra0=np.array([float(r["ra0"]) for r in arr]),
                dec0=np.array([float(r["dec0"]) for r in arr]),
                rad=np.array([float(r["radius_deg"]) for r in arr]),
                rows=arr)
        self._open = OrderedDict()                              # file -> (hdul, {hdu: WCS})

    def _hdu(self, file, hdu):
        if file not in self._open:
            if len(self._open) >= MAX_OPEN:
                old, (h, _) = self._open.popitem(last=False)
                h.close()
            self._open[file] = (fits.open(file, memmap=True), {})
        hdul, wcs_cache = self._open[file]
        self._open.move_to_end(file)
        if hdu not in wcs_cache:
            wcs_cache[hdu] = WCS(hdul[hdu].header)
        return hdul[hdu], wcs_cache[hdu]

    def _candidates(self, band, ra_c, dec_c, half_deg):
        d = self.by_band[band]
        sep = np.degrees(np.arccos(np.clip(
            np.sin(np.radians(dec_c)) * np.sin(np.radians(d["dec0"]))
            + np.cos(np.radians(dec_c)) * np.cos(np.radians(d["dec0"])) * np.cos(np.radians(ra_c - d["ra0"])), -1, 1)))
        idx = np.nonzero(sep <= d["rad"] + half_deg)[0]
        return [d["rows"][i] for i in idx]

    def _inside(self, row, ra, dec):
        """True if every test point of the tile lies inside this CCD with `margin` pixels to spare."""
        _, w = self._hdu(row["file"], int(row["hdu"]))
        x, y = w.world_to_pixel_values(ra, dec)
        m = self.margin
        return bool(np.all((x >= m) & (x <= int(row["nx"]) - 1 - m) & (y >= m) & (y <= int(row["ny"]) - 1 - m)))

    def _test_points(self, ra_c, dec_c, fov_arcsec):
        """Corners, edge midpoints and centre of the output tile (a CCD that holds these holds the tile)."""
        ra, dec = output_grid_radec(ra_c, dec_c, fov_arcsec, self.size)
        n = self.size - 1
        pts = [(0, 0), (0, n), (n, 0), (n, n), (0, n // 2), (n, n // 2), (n // 2, 0), (n // 2, n), (n // 2, n // 2)]
        return np.array([ra[y, x] for x, y in pts]), np.array([dec[y, x] for x, y in pts])

    def covers(self, ra_c, dec_c, fov_arcsec):
        """True if every band has at least one CCD that holds the whole tile."""
        half = math.radians(fov_arcsec / 3600.0 / 2 * math.sqrt(2)) * 180 / math.pi
        ra, dec = self._test_points(ra_c, dec_c, fov_arcsec)
        for b in BANDS:
            if not any(self._inside(r, ra, dec) for r in self._candidates(b, ra_c, dec_c, half)):
                return False
        return True

    def fetch(self, ra_c, dec_c, fov_arcsec):
        """Three uint8 arrays (H-alpha, r, i) of the tile, or raise NoRaw(reason). Same geometry as the mosaic path."""
        half = fov_arcsec / 3600.0 / 2 * math.sqrt(2)
        ra_t, dec_t = self._test_points(ra_c, dec_c, fov_arcsec)
        ra_g, dec_g = output_grid_radec(ra_c, dec_c, fov_arcsec, self.size)
        out = []
        for b in BANDS:
            chosen = None
            for r in self._candidates(b, ra_c, dec_c, half):
                if self._inside(r, ra_t, dec_t):
                    chosen = r
                    break
            if chosen is None:
                raise NoRaw(f"{b}: no single CCD holds the whole tile")
            hdu, w = self._hdu(chosen["file"], int(chosen["hdu"]))
            vals = self._sample(hdu, w, ra_g, dec_g)
            bad = ~np.isfinite(vals) | (vals == 0)
            if bad.mean() > self.max_nodata:
                raise NoRaw(f"{b}: {100 * bad.mean():.2f}% no-data pixels in the tile")
            out.append(_zscale_u8(vals))
        return out

    @staticmethod
    def _sample(hdu, w, ra, dec):
        """Bilinear sampling of an image HDU at sky positions (ra, dec). Reads only the needed rows of the file."""
        x, y = w.world_to_pixel_values(ra, dec)
        ny, nx = hdu.data.shape
        x0, y0 = int(np.floor(x.min())) - 1, int(np.floor(y.min())) - 1
        x1, y1 = int(np.ceil(x.max())) + 2, int(np.ceil(y.max())) + 2
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(nx, x1), min(ny, y1)
        sub = np.asarray(hdu.data[y0:y1, x0:x1], dtype=np.float64)
        xs, ys = x - x0, y - y0
        xi = np.clip(np.floor(xs).astype(int), 0, sub.shape[1] - 2)
        yi = np.clip(np.floor(ys).astype(int), 0, sub.shape[0] - 2)
        fx, fy = xs - xi, ys - yi
        v = (sub[yi, xi] * (1 - fx) * (1 - fy) + sub[yi, xi + 1] * fx * (1 - fy)
             + sub[yi + 1, xi] * (1 - fx) * fy + sub[yi + 1, xi + 1] * fx * fy)
        off = (x < x0) | (x > x1 - 1) | (y < y0) | (y > y1 - 1)
        v[off] = np.nan
        return v


class NoRaw(RuntimeError):
    pass


def _zscale_u8(vals):
    """zscale stretch (as in Sun et al.) to uint8. NaN / no-data become 0."""
    good = np.isfinite(vals) & (vals != 0)
    if good.sum() < 100:
        return np.zeros(vals.shape, np.uint8)
    lo, hi = ZScaleInterval().get_limits(vals[good])
    if hi <= lo:
        hi = lo + 1e-9
    u = np.clip((np.where(good, vals, lo) - lo) / (hi - lo), 0.0, 1.0) * 255.0
    return np.round(u).astype(np.uint8)


# ---------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------
def _selftest_synthetic(tmp):
    """Writes three fake TAN frames (one per band, offset pointings, one CCD each), a known blob at a known sky
    position, and checks that the cutout puts the blob where the geometry says it should."""
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    ra0, dec0, ps = 292.5, 19.4, 0.33 / 3600.0
    nx = ny = 1200
    yy, xx = np.mgrid[0:ny, 0:nx]
    rng = np.random.default_rng(3)
    target = (ra0 + 0.02 / math.cos(math.radians(dec0)), dec0 - 0.01)
    rows = []
    for band, dra, ddec in (("Halpha", 0.0, 0.0), ("r", 0.0007, -0.0004), ("i", -0.0003, 0.0006)):
        w = WCS(naxis=2)
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        w.wcs.crval = [ra0 + dra, dec0 + ddec]
        w.wcs.crpix = [nx / 2 + 0.5, ny / 2 + 0.5]
        w.wcs.cdelt = [-ps, ps]
        data = (100 + rng.normal(0, 3, (ny, nx))).astype(np.float32)
        x, y = w.world_to_pixel_values(*target)
        if band != "i":                                             # the nebula is seen in H-alpha and r only
            data += 400 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 3.0 ** 2)).astype(np.float32)
        hdr = w.to_header()
        hdr["FILTER"] = band
        fn = tmp / f"synth_{band}.fits"
        fits.PrimaryHDU(data, header=hdr).writeto(fn, overwrite=True)
        rows.append([str(fn), 0, {"Halpha": "halpha"}.get(band, band), nx, ny, f"{ra0 + dra:.6f}",
                     f"{dec0 + ddec:.6f}", f"{0.5 * math.hypot(nx, ny) * ps:.5f}", f"{ps * 3600:.4f}"])
    idx = tmp / "synth_index.csv"
    with open(idx, "w", newline="") as f:
        cw = csv.writer(f, lineterminator="\n")
        cw.writerow(["file", "hdu", "band", "nx", "ny", "ra0", "dec0", "radius_deg", "pixscale_arcsec"])
        cw.writerows(rows)
    ri = RawIndex(idx, margin=8, size=512)
    fov = 512 * 0.33
    assert ri.covers(*target, fov), "synthetic tile should be covered"
    bands = ri.fetch(target[0], target[1], fov)
    # zscale saturates the blob, so locate it by the centroid of its saturated core (not by the single peak pixel)
    h = bands[0].astype(float)
    ys, xs = np.nonzero(h >= 250)
    cx, cy = xs.mean(), ys.mean()
    # the target is the tile centre by construction
    err = math.hypot(cx - 256, cy - 256)
    print(f"synthetic: blob centroid at ({cx:.1f},{cy:.1f}), expected (256,256): error {err:.2f} px")
    assert err <= 2.0, "geometry is wrong: blob is not at the tile centre"
    far = ri.covers(ra0 + 0.5, dec0, fov)
    assert not far, "a tile 0.5 deg away must not be covered"
    print("synthetic test PASSED (coverage, geometry, no-data check)")
    return bands


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("index", help="index a folder of raw FITS frames")
    a.add_argument("--folder", required=True)
    a.add_argument("--out", default="raw_index.csv")
    b = sub.add_parser("selftest", help="synthetic test (no internet, no survey data needed)")
    b.add_argument("--tmp", default="raw_selftest_tmp")
    c = sub.add_parser("cutout", help="fetch one tile from a real index and save a PNG")
    c.add_argument("--index", required=True)
    c.add_argument("--ra", type=float, required=True)
    c.add_argument("--dec", type=float, required=True)
    c.add_argument("--fov", type=float, default=169.0)
    c.add_argument("--out", default="raw_cutout.png")
    args = ap.parse_args()
    if args.cmd == "index":
        index_folder(args.folder, args.out)
    elif args.cmd == "selftest":
        _selftest_synthetic(args.tmp)
    else:
        from PIL import Image
        ri = RawIndex(args.index)
        ok = ri.covers(args.ra, args.dec, args.fov)
        print(f"coverage of all three bands at ({args.ra}, {args.dec}), fov {args.fov}\": {'YES' if ok else 'NO'}")
        if ok:
            bands = ri.fetch(args.ra, args.dec, args.fov)
            Image.merge("RGB", [Image.fromarray(x) for x in bands]).save(args.out)
            print(f"saved {args.out}")


if __name__ == "__main__":
    main()
