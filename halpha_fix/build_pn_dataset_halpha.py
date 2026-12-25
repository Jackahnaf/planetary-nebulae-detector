#!/usr/bin/env python3
"""
*** H-ALPHA VERSION of build_pn_dataset.py ***
Same code as the DSS/Legacy builder, but the DEFAULTS write to pn_dataset_ha/ from the H-alpha source, so a
forgotten option can never end up in your DSS folders:
    --source halpha   --out pn_dataset_ha   --min-fov-arcsec 134   --min-diam-arcsec 6   --per-pn 2

DEFECT-AWARE VERSION (halpha_fix). The CDS IPHAS / VPHAS+ mosaics have holes and un-matched field/chip
backgrounds, so some cutouts came back with black/fill strips, clipped rectangles or background seams. Instead
of throwing such a frame away, the H-alpha source now RECOVERS it:
    1. every fetched frame is checked with halpha_defects.find_defects (nodata, fill, clipped patch, seam);
    2. if it is defective, the other H-alpha survey (IPHAS <-> VPHAS+) is tried at the same pointing;
    3. then the frame is SHIFTED (target kept inside, same zoom) just far enough that the known defect falls
       outside it, and refetched (up to --max-shifts times);
    4. then a NEW random placement / zoom is drawn from the same distribution (up to --max-redraws times).
    Only a target that sits inside a survey hole itself is skipped. Every attempt is logged to
    <out>/fetch_log[_shardN].csv, and a recovery summary is printed at the end.
Optional: --fetch-format fits gets exact no-data masks (NaN) and does the hips2fits contrast cut locally
(test it first with ha_fetch_selftest.py); --moc-dir uses survey coverage maps to skip hopeless requests.

Build an object-detection dataset of TRUE planetary nebulae (PNe) from the
HASH PN database (https://hashpn.space).

What it does
------------
1. Reads a CSV you exported from HASH (true PNe only: PNstat = 'T').
2. For each PN, requests a fixed-size (default 512x512 px) cutout from public
   cutout services (Legacy Surveys, then STScI DSS; CDS hips2fits optional), with the PN placed at a RANDOM position in the frame
   (not always centred) and at a random apparent size.
3. Computes the exact pixel location of the PN with a gnomonic (TAN)
   projection, so the square matches the nebula's catalogued diameter.
4. Saves, for each cutout:
     images/   clean image            <- train on THESE
     labels/   YOLO-format label      (class cx cy w h, normalised)
     preview/  image with the square drawn on it (for eyeballing only)
   plus annotations.csv with the same boxes in pixel coordinates.

Why clean + preview? A box burned into the training image lets the model learn
to find the drawn box instead of the nebula. Keep the drawn version for
sanity-checking only.

Usage
-----
    pip install requests pillow numpy
    python build_pn_dataset.py --catalog hash_true_pne.csv --out pn_dataset \
        --size 512 --per-pn 2 --source legacy,dss

Getting the catalog from HASH
-----------------------------
In the HASH web interface, use the SQL/table query to select the true PNe
(PNstat = 'T') and export as CSV. The script needs, at minimum, columns for
RA (deg), Dec (deg) and major diameter (arcsec). Common HASH names are
auto-detected (DRAJ2000, DDECJ2000, MajDiam, Name / PNG). Override with
--ra-col / --dec-col / --diam-col / --name-col if yours differ.
"""

import argparse
import csv
import io
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw

import halpha_defects as hd

# CDS runs two independent endpoints; we fall back to the second if the first is down
HIPS2FITS_ENDPOINTS = [
    "https://alasky.cds.unistra.fr/hips-image-services/hips2fits",
    "https://alaskybis.cds.unistra.fr/hips-image-services/hips2fits",
]
LEGACY_URL = "https://www.legacysurvey.org/viewer/jpeg-cutout"
DSS_URL = "https://archive.stsci.edu/cgi-bin/dss_search"

RA_CANDIDATES = ["DRAJ2000", "draj2000", "RAJ2000", "RA", "ra"]
DEC_CANDIDATES = ["DDECJ2000", "ddecj2000", "DECJ2000", "DEC", "Dec", "dec"]
DIAM_CANDIDATES = ["MajDiam", "majdiam", "MajDiam_arcsec", "Diam", "diam", "Size"]
NAME_CANDIDATES = ["Name", "name", "PNG", "png", "idPNMain"]
STATUS_CANDIDATES = ["PNstat", "pnstat", "status", "Status"]


# --------------------------------------------------------------------------
# Geometry: gnomonic (TAN) projection, north up, east left (sky-view standard)
# --------------------------------------------------------------------------
def sky_to_pixel(ra, dec, ra0, dec0, scale_arcsec, size):
    """Project (ra, dec) [deg] onto an image of `size` px centred on (ra0, dec0)."""
    ra, dec, ra0, dec0 = map(math.radians, (ra, dec, ra0, dec0))
    dra = ra - ra0
    cos_c = math.sin(dec0) * math.sin(dec) + math.cos(dec0) * math.cos(dec) * math.cos(dra)
    xi = math.cos(dec) * math.sin(dra) / cos_c                      # east (rad)
    eta = (math.cos(dec0) * math.sin(dec)
           - math.sin(dec0) * math.cos(dec) * math.cos(dra)) / cos_c  # north (rad)
    scale = math.radians(scale_arcsec / 3600.0)                     # rad / px
    x = size / 2.0 - xi / scale
    y = size / 2.0 - eta / scale
    return x, y


def tangent_to_sky(xi, eta, ra0, dec0):
    """Inverse gnomonic: tangent-plane offsets (rad) -> (ra, dec) in deg."""
    ra0, dec0 = math.radians(ra0), math.radians(dec0)
    rho = math.hypot(xi, eta)
    if rho == 0:
        return math.degrees(ra0), math.degrees(dec0)
    c = math.atan(rho)
    dec = math.asin(math.cos(c) * math.sin(dec0) + eta * math.sin(c) * math.cos(dec0) / rho)
    ra = ra0 + math.atan2(xi * math.sin(c),
                          rho * math.cos(dec0) * math.cos(c) - eta * math.sin(dec0) * math.sin(c))
    return math.degrees(ra) % 360.0, math.degrees(dec)


def plan_cutout(ra, dec, diam_arcsec, size, rng, pad=1.15,
                frac_range=(0.12, 0.50), edge_margin=8, min_fov_arcsec=60.0,
                max_fov_arcsec=float("inf")):
    """
    Decide where to point the cutout so the PN lands at a random spot.

    Returns dict with image-centre (ra_c, dec_c), fov, and the square in pixels,
    or None if the square cannot fit inside the frame for this source's limits.
    """
    side_arcsec = diam_arcsec * pad
    # Apparent size: square covers a random fraction of the frame
    frac = rng.uniform(*frac_range)
    fov_arcsec = min(max(side_arcsec / frac, min_fov_arcsec), max_fov_arcsec)
    scale = fov_arcsec / size                       # arcsec / px
    side_px = side_arcsec / scale
    half = side_px / 2.0
    if side_px > size - 2 * edge_margin:            # nebula too big for this source's max field
        return None

    # Random PN position such that the whole square stays inside the frame
    lo, hi = half + edge_margin, size - half - edge_margin
    if hi <= lo:                                    # PN almost fills frame -> centre it
        px = py = size / 2.0
    else:
        px, py = rng.uniform(lo, hi), rng.uniform(lo, hi)

    # Tangent plane at the PN: image centre offset so PN lands on (px, py)
    scale_rad = math.radians(scale / 3600.0)
    xi_c = (px - size / 2.0) * scale_rad
    eta_c = (py - size / 2.0) * scale_rad
    ra_c, dec_c = tangent_to_sky(xi_c, eta_c, ra, dec)

    # Re-project the PN from the actual centre to get the exact pixel position
    px, py = sky_to_pixel(ra, dec, ra_c, dec_c, scale, size)
    box = (px - half, py - half, px + half, py + half)
    return dict(ra_c=ra_c, dec_c=dec_c, fov_arcsec=fov_arcsec, scale=scale,
                cx=px, cy=py, side_px=side_px, box=box)


# --------------------------------------------------------------------------
# Image fetching: several independent cutout services, tried in order.
# All return north-up / east-left images centred on (ra_c, dec_c), which is
# what the projection maths above assumes.
# --------------------------------------------------------------------------
class NoImage(RuntimeError):
    pass


def _check(img):
    """Reject empty frames (services return black/blank images outside their footprint)."""
    a = np.asarray(img.convert("L"), dtype=np.float32)
    if a.std() < 2.0 or a.mean() < 2.0:
        raise NoImage("blank image (outside survey footprint?)")
    return img


def _get_image(url, params, timeout):
    r = requests.get(url, params=params, timeout=timeout)
    if r.status_code != 200 or not r.headers.get("content-type", "").startswith("image"):
        raise NoImage(f"{url}: HTTP {r.status_code}")
    return Image.open(io.BytesIO(r.content)).convert("RGB")


def fetch_hips(ra_c, dec_c, fov_arcsec, size, opts, timeout):
    params = {"hips": opts.survey, "width": size, "height": size,
              "fov": fov_arcsec / 3600.0, "projection": "TAN", "coordsys": "icrs",
              "rotation_angle": 0.0, "ra": ra_c, "dec": dec_c, "format": "jpg"}
    last = None
    for url in HIPS2FITS_ENDPOINTS:
        try:
            return _get_image(url, params, timeout)
        except (NoImage, requests.RequestException) as e:
            last = e
    raise NoImage(f"hips2fits: {last}")


def fetch_legacy(ra_c, dec_c, fov_arcsec, size, opts, timeout):
    """DESI Legacy Imaging Surveys viewer (max 512 px). Dec > ~-70, mostly |b| > 18;
    use --ls-layer decaps2 for the southern Galactic plane."""
    if size > 512:
        raise NoImage("legacy cutouts are limited to 512 px; use --size 512 or smaller")
    params = {"ra": ra_c, "dec": dec_c, "size": size, "layer": opts.ls_layer,
              "pixscale": fov_arcsec / size}
    return _get_image(LEGACY_URL, params, timeout)


def fetch_dss(ra_c, dec_c, fov_arcsec, size, opts, timeout):
    """STScI Digitized Sky Survey: all-sky, greyscale photographic plates, <= 60 arcmin."""
    arcmin = fov_arcsec / 60.0
    if arcmin > 60:
        raise NoImage("DSS field of view limited to 60 arcmin")
    params = {"v": opts.dss_version, "r": f"{ra_c:.6f}", "d": f"{dec_c:.6f}", "e": "J2000",
              "h": f"{arcmin:.3f}", "w": f"{arcmin:.3f}", "f": "gif", "c": "none",
              "fov": "NONE", "v3": ""}
    return _get_image(DSS_URL, params, timeout).resize((size, size), Image.LANCZOS)


# --- H-alpha composites (IPHAS north / VPHAS+ south), built like the paper's r, i, H-alpha images ----------
HALPHA_BANDS = {                      # (H-alpha, r, i) HiPS ids on the CDS hips2fits service
    "iphas": ("CDS/P/IPHAS/DR2/halpha", "CDS/P/IPHAS/DR2/r", "CDS/P/IPHAS/DR2/i"),
    "vphas": ("CDS/P/VPHAS/DR4/Halpha", "CDS/P/VPHAS/DR4/r", "CDS/P/VPHAS/DR4/i"),
}


def _radec_to_lb(ra_deg, dec_deg):
    ra0, dec0, l0 = map(math.radians, (192.85948, 27.12825, 122.93192))
    ra, dec = math.radians(ra_deg), math.radians(dec_deg)
    sin_b = math.sin(dec) * math.sin(dec0) + math.cos(dec) * math.cos(dec0) * math.cos(ra - ra0)
    b = math.asin(max(-1.0, min(1.0, sin_b)))
    y = math.cos(dec) * math.sin(ra - ra0)
    x = math.sin(dec) * math.cos(dec0) - math.cos(dec) * math.sin(dec0) * math.cos(ra - ra0)
    return math.degrees(l0 - math.atan2(y, x)) % 360.0, math.degrees(b)


def halpha_survey_order(ra, dec):
    """Which H-alpha surveys could cover this position (generous: the image request decides).
    IPHAS: |b|<5, l=30-215. VPHAS+: |b|<5 south of dec ~+5, plus the bulge region (|b|<10)."""
    l, b = _radec_to_lb(ra, dec)
    order = []
    if 25 <= l <= 220 and abs(b) <= 7:
        order.append("iphas")
    if dec <= 6 and abs(b) <= 12:
        order.append("vphas")
    return order


def _hips_band(hips, ra_c, dec_c, fov_arcsec, size, timeout, fmt="jpg"):
    """One band from hips2fits. Returns (uint8 array, nodata mask or None).
    fmt=jpg : the server applies its own contrast cut (what all existing frames used); no-data is a flat fill.
    fmt=fits: float data; NaN = no data (exact mask); the same 0.5-99.5 percentile linear cut is applied here."""
    params = {"hips": hips, "width": size, "height": size, "fov": fov_arcsec / 3600.0, "projection": "TAN",
              "coordsys": "icrs", "rotation_angle": 0.0, "ra": ra_c, "dec": dec_c, "format": fmt}
    last = None
    for url in HIPS2FITS_ENDPOINTS:
        try:
            if fmt == "jpg":
                return np.asarray(_get_image(url, params, timeout).convert("L")), None
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code != 200 or not r.content[:6] == b"SIMPLE":
                raise NoImage(f"{url}: HTTP {r.status_code} (no FITS)")
            data = hd.read_fits_image(r.content)
            if data.shape != (size, size):
                raise NoImage(f"{url}: FITS has shape {data.shape}")
            nan = ~np.isfinite(data)
            return hd.stretch_like_hips2fits(data), nan
        except (NoImage, requests.RequestException, ValueError, KeyError) as e:
            last = e
    raise NoImage(f"{hips}: {last}")


def uncovered_fraction(bands, block=8):
    """LEGACY rule, kept so old scripts that import it still work: fraction of block x block tiles in which ALL
    THREE bands are exactly constant. NOTE: JPEG compression also flattens tiles of quiet dark sky, so this
    over-counts; halpha_defects.find_defects is the replacement (large blocks only, plus clipped patches/seams)."""
    h, w = bands[0].shape
    hb, wb = h // block, w // block
    flat = np.ones((hb, wb), bool)
    for b in bands:
        t = np.asarray(b)[: hb * block, : wb * block].reshape(hb, block, wb, block).astype(np.float32)
        flat &= (t.max(axis=(1, 3)) - t.min(axis=(1, 3))) == 0
    return float(flat.mean())


# --- optional coverage maps (MOCs) to skip surveys that cannot cover a frame ---------------------------------
_MOCS = {}


def load_mocs(moc_dir):
    """Read <moc_dir>/<hips id with / -> _>.fits for every H-alpha band (download them once with
    `python ha_fetch_selftest.py --download-mocs <moc_dir>`). Needs `pip install mocpy`. Silently does
    nothing if mocpy or the files are missing (the image request then decides, as before)."""
    if not moc_dir:
        return 0
    try:
        from mocpy import MOC
    except ImportError:
        print("  --moc-dir given but mocpy is not installed: coverage pre-check disabled")
        return 0
    n = 0
    for bands in HALPHA_BANDS.values():
        for hips in bands:
            path = Path(moc_dir) / (hips.replace("/", "_") + ".fits")
            if path.exists():
                try:
                    _MOCS[hips] = MOC.from_fits(str(path))
                    n += 1
                except Exception as e:                     # noqa: BLE001 - a broken MOC must not stop the run
                    print(f"  could not read {path}: {e}")
    print(f"  coverage maps loaded: {n} of {sum(len(b) for b in HALPHA_BANDS.values())}")
    return n


def _moc_contains(moc, ra, dec):
    ra, dec = np.atleast_1d(ra), np.atleast_1d(dec)
    try:
        import astropy.units as u
        if hasattr(moc, "contains_lonlat"):
            return np.asarray(moc.contains_lonlat(ra * u.deg, dec * u.deg))
        return np.asarray(moc.contains(ra * u.deg, dec * u.deg))
    except Exception:                                      # noqa: BLE001 - unknown mocpy version: do not filter
        return np.ones(ra.shape, bool)


def frame_corners(ra_c, dec_c, fov_arcsec, n=3):
    """n x n grid of sky positions spanning the frame (for coverage checks)."""
    half = math.radians(fov_arcsec / 3600.0) / 2.0
    pts = [tangent_to_sky(x, y, ra_c, dec_c) for x in np.linspace(-half, half, n) for y in np.linspace(-half, half, n)]
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def survey_candidates(ra_c, dec_c, fov_arcsec):
    """H-alpha surveys worth requesting for this frame: the l/b rule, then (if MOCs are loaded) only surveys whose
    three bands all cover the whole frame."""
    order = halpha_survey_order(ra_c, dec_c)
    if not _MOCS:
        return order
    ra, dec = frame_corners(ra_c, dec_c, fov_arcsec)
    keep = []
    for key in order:
        ok = True
        for hips in HALPHA_BANDS[key]:
            if hips in _MOCS and not _moc_contains(_MOCS[hips], ra, dec).all():
                ok = False
                break
        if ok:
            keep.append(key)
    return keep


class DefectiveFrame(NoImage):
    """A frame came back but has survey defects. Carries the defect report (with the pixel mask) and the survey."""
    def __init__(self, msg, report, key):
        super().__init__(msg)
        self.report, self.key = report, key


def _jpeg_roundtrip(arr, quality=95):
    """The three uint8 bands as they come back from the saved JPEG (same settings as the builders' img.save)."""
    buf = io.BytesIO()
    Image.merge("RGB", tuple(Image.fromarray(a) for a in arr)).save(buf, "JPEG", quality=quality)
    buf.seek(0)
    rgb = np.asarray(Image.open(buf).convert("RGB"))
    return [rgb[..., 0], rgb[..., 1], rgb[..., 2]]


def fetch_halpha_frame(key, ra_c, dec_c, fov_arcsec, size, opts, timeout, target_box=None):
    """Fetch one (H-alpha, r, i) composite from one survey and check it. Returns (img, report) for a clean frame;
    raises DefectiveFrame (with the mask) for a defective one, NoImage for a miss."""
    fmt = getattr(opts, "fetch_format", "jpg")
    got = []
    for hips in HALPHA_BANDS[key]:
        try:
            got.append(_hips_band(hips, ra_c, dec_c, fov_arcsec, size, timeout, fmt))
        except NoImage:
            if fmt == "fits":                               # FITS not offered for this band -> fall back to JPEG
                got.append(_hips_band(hips, ra_c, dec_c, fov_arcsec, size, timeout, "jpg"))
            else:
                raise
    arr = [g[0] for g in got]
    nan = None
    if any(g[1] is not None for g in got):
        nan = np.zeros(arr[0].shape, bool)
        for g in got:
            if g[1] is not None:
                nan |= g[1]
    if all(a.std() < 1.0 for a in arr) or (nan is not None and nan.mean() > 0.95):
        raise NoImage(f"{key}: blank (position not covered)")
    # Judge the frame exactly as it will be stored. The dataset is saved as a JPEG (quality 95) and the QC reads that
    # file back. Re-encoding removes the ringing left by the server's own JPEG, so a black no-data block that is not
    # exactly flat here becomes flat in the saved file: the old check passed such frames and the QC then failed them.
    rep = hd.find_defects(_jpeg_roundtrip(arr), nanmask=nan, target_box=target_box)
    if hd.is_defective(rep, getattr(opts, "max_blank_frac", hd.DEFAULT_MAX_BAD_FRAC),
                       getattr(opts, "max_seams", hd.DEFAULT_MAX_SEAMS)):
        raise DefectiveFrame(f"{key}: {hd.describe(rep)}", rep, key)
    return Image.merge("RGB", tuple(Image.fromarray(a) for a in arr)), rep


def fetch_halpha(ra_c, dec_c, fov_arcsec, size, opts, timeout):
    """RGB composite: red = H-alpha, green = r, blue = i. PNe are bright in H-alpha (and in r, which
    contains the line) but absent in i, so they stand out as red against white-ish stars.
    Single-shot version (no recovery), kept for fetch_one(); defective frames raise NoImage."""
    order = survey_candidates(ra_c, dec_c, fov_arcsec)
    if not order:
        raise NoImage("outside the IPHAS / VPHAS+ regions")
    last = None
    for key in order:
        try:
            return fetch_halpha_frame(key, ra_c, dec_c, fov_arcsec, size, opts, timeout)[0]
        except NoImage as e:
            last = e
    raise NoImage(str(last))


def pixel_to_sky(x, y, ra_c, dec_c, scale_arcsec, size):
    """Inverse of sky_to_pixel for a frame centred on (ra_c, dec_c)."""
    s = math.radians(scale_arcsec / 3600.0)
    return tangent_to_sky((size / 2.0 - x) * s, (size / 2.0 - y) * s, ra_c, dec_c)


def fetch_halpha_recovering(ra_c, dec_c, fov_arcsec, size, opts, rng, target=None, edge_margin=8,
                            accept_centre=None, budget=None, timeout=60):
    """
    Fetch a clean H-alpha frame near (ra_c, dec_c), moving the frame away from survey defects if needed.

    target: (ra, dec, side_px) of the labelled object, or None for a background frame. The object is kept fully
            inside the frame (edge_margin px to spare) whenever the frame is shifted.
    accept_centre(ra, dec) -> bool: optional veto of a shifted centre (negatives: stay away from known objects).
    budget: dict with key "frames" = frames still allowed for this target (shared across calls; decremented).
    Returns (img, ra_c, dec_c, info). Raises NoImage(reason) if no clean frame was found; info is attached as .info
    """
    scale = fov_arcsec / size
    info = dict(frames=0, shifts=0, survey="", seen=[])
    for _ in range(getattr(opts, "max_shifts", 3) + 1):
        order = survey_candidates(ra_c, dec_c, fov_arcsec)
        if not order:
            err = NoImage("outside the IPHAS / VPHAS+ coverage")
            err.info = info
            raise err
        box = None
        if target is not None:
            tx, ty = sky_to_pixel(target[0], target[1], ra_c, dec_c, scale, size)
            h = target[2] / 2.0
            box = (tx - h, ty - h, tx + h, ty + h)
        worst, last = None, None
        for key in order:
            if budget is not None:
                if budget["frames"] <= 0:
                    err = NoImage("request budget for this target used up")
                    err.info = info
                    raise err
                budget["frames"] -= 1
            info["frames"] += 1
            try:
                img, rep = fetch_halpha_frame(key, ra_c, dec_c, fov_arcsec, size, opts, timeout, target_box=box)
                info["survey"] = key
                return img, ra_c, dec_c, info
            except DefectiveFrame as d:
                info["seen"].append(f"{d.key}:{hd.main_category(d.report)}")
                if worst is None or d.report["bad_frac"] + d.report["n_seams"] < \
                        worst.report["bad_frac"] + worst.report["n_seams"]:
                    worst = d                                # keep the LEAST defective survey to steer by
            except (NoImage, requests.RequestException) as e:
                info["seen"].append(f"{key}:miss")
                last = e
            time.sleep(getattr(opts, "delay", 0.3))
        if worst is None:
            err = NoImage(f"no image ({last})")
            err.info = info
            raise err
        shift = hd.choose_shift(worst.report["mask"], box=box, edge_margin=edge_margin, rng=rng,
                                max_shift=getattr(opts, "max_shift_px", size // 2))
        if shift is None:
            err = NoImage("defect covers the target" if box is not None else "no clean shift")
            err.info = info
            raise err
        new_ra, new_dec = pixel_to_sky(size / 2.0 + shift[0], size / 2.0 + shift[1], ra_c, dec_c, scale, size)
        if accept_centre is not None and not accept_centre(new_ra, new_dec):
            err = NoImage("shifted frame would include a known object")
            err.info = info
            raise err
        ra_c, dec_c = new_ra, new_dec
        info["shifts"] += 1
    err = NoImage("still defective after the allowed shifts")
    err.info = info
    raise err


SOURCES = {"hips": fetch_hips, "legacy": fetch_legacy, "dss": fetch_dss, "halpha": fetch_halpha}


def native_arcsec_per_px(src, opts):
    """Approximate native pixel scale of each source (used to limit over-zooming)."""
    if src == "legacy":
        return 0.262
    if src == "halpha":
        return 0.26                                  # IPHAS 0.33"/px, VPHAS+ 0.21"/px
    if src == "dss":
        return 1.7 if opts.dss_version.startswith(("dss1", "poss1")) else 1.0
    return 1.0                                       # hips: default DSS2 colour


def source_limits(src, size, opts):
    """(min_fov, max_fov) in arcsec for a source.

    min_fov stops us zooming in past `max_upsample` x the native resolution
    (beyond that you only get blur). DSS cutouts are capped at 60 arcmin.
    """
    min_fov = max(opts.min_fov_arcsec, size * native_arcsec_per_px(src, opts) / opts.max_upsample)
    max_fov = {"dss": 3600.0, "halpha": 1800.0}.get(src, float("inf"))
    return min_fov, max_fov


def fetch_one(src, ra_c, dec_c, fov_arcsec, size, opts, retries=2, timeout=60):
    """Fetch from a single source. Raises NoImage on a definitive miss."""
    for attempt in range(retries):
        try:
            return _check(SOURCES[src](ra_c, dec_c, fov_arcsec, size, opts, timeout))
        except requests.RequestException as e:
            err = e
            time.sleep(2 * (attempt + 1))               # network hiccup -> retry
    raise NoImage(f"{src}: {err}")


# --------------------------------------------------------------------------
# Catalog handling
# --------------------------------------------------------------------------
def pick(cols, override, candidates, what):
    if override:
        if override not in cols:
            sys.exit(f"Column '{override}' not found. Available: {cols}")
        return override
    for c in candidates:
        if c in cols:
            return c
    sys.exit(f"Could not auto-detect the {what} column. Available: {cols}\n"
             f"Pass it explicitly with the matching --*-col flag.")


def load_catalog(path, args):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit("Catalog is empty.")
    cols = list(rows[0].keys())
    c_ra = pick(cols, args.ra_col, RA_CANDIDATES, "RA")
    c_dec = pick(cols, args.dec_col, DEC_CANDIDATES, "Dec")
    c_diam = pick(cols, args.diam_col, DIAM_CANDIDATES, "diameter")
    c_name = next((c for c in ([args.name_col] if args.name_col else NAME_CANDIDATES) if c in cols), None)
    c_stat = next((c for c in STATUS_CANDIDATES if c in cols), None)

    allowed = None if args.status.strip().lower() == "any" else \
        {x.strip().upper() for x in args.status.split(",")} | ({"TRUE"} if "T" in args.status.upper().split(",") else set())
    out, skipped = [], 0
    for i, r in enumerate(rows):
        if c_stat and allowed is not None and r[c_stat].strip().upper() not in allowed:
            skipped += 1
            continue
        try:
            ra, dec, diam = float(r[c_ra]), float(r[c_dec]), float(r[c_diam])
        except (ValueError, TypeError):
            skipped += 1
            continue
        if not (0 <= ra < 360 and -90 <= dec <= 90) or diam <= 0:
            skipped += 1
            continue
        name = (r[c_name].strip() if c_name and r[c_name] else f"pn{i}")
        safe = "".join(ch if ch.isalnum() or ch in "-_+." else "_" for ch in name)
        out.append(dict(name=safe, ra=ra, dec=dec, diam=diam,
                        subtype=(r.get("mimic_type") or "").strip()))
    print(f"Catalog: {len(out)} usable objects ({skipped} skipped: wrong status / missing coords or size)")
    return out


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def fetch_target_halpha(pn, stem, args):
    """
    Clean H-alpha frame for one output image of a labelled object.
    Redraw 0 is the SAME random placement the old builder used; if its frame is defective it is shifted away
    from the defect (fetch_halpha_recovering); if that fails, new placements are drawn from the same
    distribution (same zoom range, same random position rule). Returns (img, plan, info) or raises NoImage.
    """
    lo_fov, hi_fov = source_limits("halpha", args.size, args)
    budget = {"frames": args.max_frames_per_target}
    shift_rng = random.Random(f"{args.seed}-{stem}-shift")
    frames = shifts = 0
    seen, last = [], None
    for redraw in range(args.max_redraws + 1):
        rng = random.Random(f"{args.seed}-{stem}" if redraw == 0 else f"{args.seed}-{stem}-redraw{redraw}")
        plan = plan_cutout(pn["ra"], pn["dec"], pn["diam"], args.size, rng,
                           pad=args.pad, frac_range=(args.min_frac, args.max_frac),
                           min_fov_arcsec=lo_fov, max_fov_arcsec=hi_fov)
        if plan is None:
            raise NoImage("nebula too large for this source")
        if plan["side_px"] < args.min_box_px:
            raise NoImage(f"box only {plan['side_px']:.0f}px")
        try:
            img, ra_c, dec_c, info = fetch_halpha_recovering(
                plan["ra_c"], plan["dec_c"], plan["fov_arcsec"], args.size, args, shift_rng,
                target=(pn["ra"], pn["dec"], plan["side_px"]), budget=budget)
        except NoImage as e:
            info = getattr(e, "info", {})
            frames += info.get("frames", 0)
            shifts += info.get("shifts", 0)
            seen += info.get("seen", [])
            last = e
            if "budget" in str(e) or "outside" in str(e):
                break
            continue
        # exact geometry for the (possibly shifted) centre
        scale = plan["fov_arcsec"] / args.size
        px, py = sky_to_pixel(pn["ra"], pn["dec"], ra_c, dec_c, scale, args.size)
        half = plan["side_px"] / 2.0
        plan.update(ra_c=ra_c, dec_c=dec_c, cx=px, cy=py, box=(px - half, py - half, px + half, py + half))
        frames += info["frames"]
        shifts += info["shifts"]
        seen += info["seen"]
        if all(x.endswith(":miss") for x in seen):
            outcome = "clean"
        elif redraw:
            outcome = "recovered_redraw"
        elif shifts:
            outcome = "recovered_shift"
        else:
            outcome = "recovered_other_survey"
        return img, plan, dict(outcome=outcome, survey=info["survey"], frames=frames, shifts=shifts,
                               redraws=redraw, seen=seen)
    err = NoImage(str(last) if last else "no clean frame")
    err.info = dict(frames=frames, shifts=shifts, redraws=args.max_redraws, seen=seen)
    raise err


def print_recovery_summary(stats):
    total = sum(stats.values())
    if not total:
        return
    print("\nH-alpha fetch summary (also in fetch_log*.csv):")
    for k in sorted(stats, key=lambda k: (k.startswith("failed"), -stats[k])):
        print(f"    {k:<60s} {stats[k]:6d}  ({100 * stats[k] / total:.1f}%)")
    bad = sum(v for k, v in stats.items() if k.startswith("failed"))
    print(f"    frames saved: {total - bad} of {total}; recovered instead of dropped: "
          f"{sum(v for k, v in stats.items() if k.startswith('recovered'))}")


def _update_classes(out, class_id, class_name):
    """Keep out/classes.txt (one name per line, line number = class id) up to date."""
    path = out / "classes.txt"
    names = path.read_text().splitlines() if path.exists() else []
    while len(names) <= class_id:
        names.append("pn" if len(names) == 0 else f"class{len(names)}")
    if names[class_id] != class_name:
        names[class_id] = class_name
        path.write_text("\n".join(names) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", required=True, help="CSV exported from HASH (true PNe)")
    ap.add_argument("--out", default="pn_dataset_ha")
    ap.add_argument("--class-id", type=int, default=0,
                    help="class number written to the label files (0 = pn, 1 = mimic)")
    ap.add_argument("--class-name", default="pn", help="name of this class (for classes.txt)")
    ap.add_argument("--prefix", default="", help="file-name prefix, e.g. mimic_ (keeps classes from colliding)")
    ap.add_argument("--status", default="T",
                    help="HASH PNstat values to keep, comma-separated (default T); 'any' keeps all. "
                         "Ignored if the CSV has no PNstat column (e.g. mimic_catalog.csv)")
    ap.add_argument("--size", type=int, default=512, help="output width = height in px")
    ap.add_argument("--per-pn", type=int, default=2, help="random cutouts per nebula")
    ap.add_argument("--source", default="halpha",
                    help="comma-separated cutout services tried in order: legacy, dss, hips, halpha "
                         "(default here: halpha = IPHAS / VPHAS+ r, i, H-alpha composites)")
    ap.add_argument("--ls-layer", default="ls-dr10",
                    help="Legacy Survey layer, e.g. ls-dr10, ls-dr9, decaps2 (southern Galactic plane)")
    ap.add_argument("--dss-version", default="poss2ukstu_red",
                    help="DSS plate set: poss2ukstu_red/blue/ir, poss1_red, dss1, ...")
    ap.add_argument("--max-blank-frac", type=float, default=hd.DEFAULT_MAX_BAD_FRAC,
                    help="halpha: a frame is defective if more than this fraction of its pixels is no-data / fill / "
                         "clipped patch (default 0.005); defective frames are recovered, not saved")
    ap.add_argument("--max-seams", type=int, default=hd.DEFAULT_MAX_SEAMS,
                    help="halpha: a frame with more background seams than this is defective (default 0)")
    ap.add_argument("--max-shifts", type=int, default=3,
                    help="halpha: times a defective frame is moved away from the defect and refetched")
    ap.add_argument("--max-redraws", type=int, default=3,
                    help="halpha: new random placements / zooms tried when shifting cannot clear the defect")
    ap.add_argument("--max-frames-per-target", type=int, default=12,
                    help="halpha: hard cap on frames (each = 3 requests) spent on one output image")
    ap.add_argument("--fetch-format", default="jpg", choices=["jpg", "fits"],
                    help="halpha: jpg = server-side contrast cut (as all existing frames); fits = exact no-data "
                         "mask + the same cut done locally (check with ha_fetch_selftest.py first)")
    ap.add_argument("--moc-dir", default="",
                    help="halpha: folder with survey coverage maps (ha_fetch_selftest.py --download-mocs); "
                         "frames a survey cannot cover are not requested. Needs mocpy")
    ap.add_argument("--survey", default="CDS/P/DSS2/color",
                    help="HiPS id used by --source hips, e.g. CDS/P/DSS2/color")
    ap.add_argument("--max-upsample", type=float, default=2.0,
                    help="never zoom in past this many times a survey's native resolution "
                         "(keeps small nebulae small instead of blurry; lower = more zoomed out)")
    ap.add_argument("--min-fov-arcsec", type=float, default=134.0,
                    help="extra absolute floor on the field of view (default: none)")
    ap.add_argument("--min-diam-arcsec", type=float, default=6.0,
                    help="skip nebulae with a catalogued diameter below this (too small to resolve)")
    ap.add_argument("--pad", type=float, default=1.15, help="square side = diameter * pad")
    ap.add_argument("--min-frac", type=float, default=0.12, help="min square size / image size")
    ap.add_argument("--max-frac", type=float, default=0.50, help="max square size / image size")
    ap.add_argument("--min-box-px", type=int, default=20, help="drop boxes smaller than this")
    ap.add_argument("--limit", type=int, default=0, help="only process first N PNe (testing)")
    ap.add_argument("--delay", type=float, default=0.3, help="seconds between requests")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shard", type=int, default=0,
                    help="this worker's index (0-based); use with --num-shards for parallel runs")
    ap.add_argument("--num-shards", type=int, default=1,
                    help="split the catalog across this many workers (e.g. a Slurm job array)")
    ap.add_argument("--ra-col"); ap.add_argument("--dec-col")
    ap.add_argument("--diam-col"); ap.add_argument("--name-col")
    args = ap.parse_args()
    args.sources = [x.strip() for x in args.source.split(",") if x.strip()]
    bad = [x for x in args.sources if x not in SOURCES]
    if bad:
        sys.exit(f"Unknown source(s) {bad}; choose from {list(SOURCES)}")

    if not (0 <= args.shard < args.num_shards):
        sys.exit("--shard must satisfy 0 <= shard < num-shards")
    out = Path(args.out)
    for d in ("images", "labels", "preview"):
        (out / d).mkdir(parents=True, exist_ok=True)

    pne = load_catalog(args.catalog, args)
    n_before = len(pne)
    pne = [p for p in pne if p["diam"] >= args.min_diam_arcsec]
    print(f"Kept {len(pne)}/{n_before} PNe with diameter >= {args.min_diam_arcsec} arcsec")
    if args.limit:
        pne = pne[: args.limit]
    pne = pne[args.shard::args.num_shards]          # each worker gets a disjoint slice
    print(f"Shard {args.shard}/{args.num_shards}: {len(pne)} PNe")

    ann_name = "annotations.csv" if args.num_shards == 1 else f"annotations_shard{args.shard}.csv"
    ann_path = out / ann_name
    new_file = not ann_path.exists()
    ann = open(ann_path, "a", newline="")
    w = csv.writer(ann, lineterminator="\n")
    if new_file:
        w.writerow(["file", "name", "ra", "dec", "diam_arcsec", "x0", "y0", "x1", "y1", "img_size", "source", "fov_arcsec", "class", "subtype"])

    if "halpha" in args.sources:
        load_mocs(args.moc_dir)
    log_path = out / ("fetch_log.csv" if args.num_shards == 1 else f"fetch_log_shard{args.shard}.csv")
    new_log = not log_path.exists()
    logf = open(log_path, "a", newline="")
    lw = csv.writer(logf, lineterminator="\n")
    if new_log:
        lw.writerow(["file", "name", "outcome", "survey", "frames", "shifts", "redraws", "defects_seen", "reason"])
    stats = {}

    ok = fail = 0
    for n, pn in enumerate(pne, 1):
        for k in range(args.per_pn):
            stem = f"{args.prefix}{pn['name']}_{k}"
            if (out / "images" / f"{stem}.jpg").exists():
                continue                                    # resume support
            img = plan = src = None
            errors = []
            for cand in args.sources:
                if cand == "halpha":                        # defect-aware fetch with recovery
                    try:
                        img, plan, info = fetch_target_halpha(pn, stem, args)
                        src = cand
                        outcome = info["outcome"]
                        lw.writerow([f"{stem}.jpg", pn["name"], outcome, info["survey"], info["frames"],
                                     info["shifts"], info["redraws"], " ".join(info["seen"]), ""])
                        stats[outcome] = stats.get(outcome, 0) + 1
                        break
                    except NoImage as e:
                        info = getattr(e, "info", {})
                        errors.append(f"halpha: {e}")
                        lw.writerow([f"{stem}.jpg", pn["name"], "failed", "", info.get("frames", 0),
                                     info.get("shifts", 0), info.get("redraws", 0),
                                     " ".join(info.get("seen", [])), str(e)])
                        stats["failed: " + str(e)[:60]] = stats.get("failed: " + str(e)[:60], 0) + 1
                        img = plan = None
                        continue
                    finally:
                        logf.flush()
                # same seed for every source -> same intended random placement
                rng = random.Random(f"{args.seed}-{stem}")
                lo_fov, hi_fov = source_limits(cand, args.size, args)
                plan = plan_cutout(pn["ra"], pn["dec"], pn["diam"], args.size, rng,
                                   pad=args.pad, frac_range=(args.min_frac, args.max_frac),
                                   min_fov_arcsec=lo_fov, max_fov_arcsec=hi_fov)
                if plan is None:
                    errors.append(f"{cand}: nebula too large for this source")
                    continue
                if plan["side_px"] < args.min_box_px:
                    errors.append(f"{cand}: box only {plan['side_px']:.0f}px")
                    plan = None
                    continue
                try:
                    img = fetch_one(cand, plan["ra_c"], plan["dec_c"], plan["fov_arcsec"],
                                    args.size, args)
                    src = cand
                    break
                except NoImage as e:
                    errors.append(str(e))
                    plan = None
            if img is None:
                print(f"[{n}/{len(pne)}] {pn['name']}: skipped ({'; '.join(errors)})")
                fail += 1
                continue
            if img.size != (args.size, args.size):
                img = img.resize((args.size, args.size), Image.LANCZOS)

            x0, y0, x1, y1 = plan["box"]
            S = args.size

            # clean image + YOLO label
            img.save(out / "images" / f"{stem}.jpg", quality=95)
            (out / "labels" / f"{stem}.txt").write_text(
                f"{args.class_id} {plan['cx']/S:.6f} {plan['cy']/S:.6f} "
                f"{plan['side_px']/S:.6f} {plan['side_px']/S:.6f}\n")

            # preview with the square drawn
            prev = img.copy()
            ImageDraw.Draw(prev).rectangle([x0, y0, x1, y1], outline=(0, 255, 0) if args.class_id == 0 else (255, 60, 60), width=2)
            prev.save(out / "preview" / f"{stem}.jpg", quality=90)

            w.writerow([f"{stem}.jpg", pn["name"], pn["ra"], pn["dec"], pn["diam"],
                        round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1), S, src, round(plan["fov_arcsec"], 1),
                        args.class_id, pn["subtype"] or args.class_name])
            ann.flush()
            ok += 1
            time.sleep(args.delay)
        if n % 25 == 0:
            print(f"  {n}/{len(pne)} PNe processed ({ok} images, {fail} failures)")

    ann.close()
    logf.close()
    _update_classes(out, args.class_id, args.class_name)
    print(f"Done. {ok} images saved to {out}/ ({fail} failures).")
    print_recovery_summary(stats)


if __name__ == "__main__":
    main()
