"""
Shared helpers for the PN candidate search (torch-free): config, sky geometry, the field box, CSV I/O, tile lookup,
model families and test-set calibration tables.

Geometry is the training builders' own (build_pn_dataset_halpha.py: north-up TAN frames, sky_to_pixel /
pixel_to_sky), so a tile is exactly what a training frame of the same field of view would have been.
"""
import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import yaml

# ------------------------------------------------------------------------------------------------ config / paths
def load_config(path, overrides=None):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for item in overrides or []:
        key, val = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return cfg


def run_dir(cfg, sub=""):
    d = Path("search_runs") / cfg["run_name"]
    if sub:
        d = d / sub
    d.mkdir(parents=True, exist_ok=True)
    return d


def all_models(cfg):
    out = []
    for members in cfg["models"]["families"].values():
        out += [m for m in members if m not in out]
    return out


def family_of(cfg):
    return {m: f for f, ms in cfg["models"]["families"].items() for m in ms}


# ------------------------------------------------------------------------------------------------ geometry
_RA_NGP, _DEC_NGP, _L_NCP = map(math.radians, (192.85948, 27.12825, 122.93192))


def radec_to_lb(ra, dec):
    ra, dec = math.radians(ra), math.radians(dec)
    sb = math.sin(dec) * math.sin(_DEC_NGP) + math.cos(dec) * math.cos(_DEC_NGP) * math.cos(ra - _RA_NGP)
    b = math.asin(max(-1.0, min(1.0, sb)))
    y = math.cos(dec) * math.sin(ra - _RA_NGP)
    x = math.sin(dec) * math.cos(_DEC_NGP) - math.cos(dec) * math.sin(_DEC_NGP) * math.cos(ra - _RA_NGP)
    return math.degrees(_L_NCP - math.atan2(y, x)) % 360.0, math.degrees(b)


def lb_to_radec(l, b):
    l, b = math.radians(l), math.radians(b)
    sd = math.sin(b) * math.sin(_DEC_NGP) + math.cos(b) * math.cos(_DEC_NGP) * math.cos(_L_NCP - l)
    dec = math.asin(max(-1.0, min(1.0, sd)))
    y = math.cos(b) * math.sin(_L_NCP - l)
    x = math.sin(b) * math.cos(_DEC_NGP) - math.cos(b) * math.sin(_DEC_NGP) * math.cos(_L_NCP - l)
    return math.degrees(_RA_NGP + math.atan2(y, x)) % 360.0, math.degrees(dec)


def tangent_to_sky(xi, eta, ra0, dec0):
    ra0, dec0 = math.radians(ra0), math.radians(dec0)
    rho = math.hypot(xi, eta)
    if rho == 0:
        return math.degrees(ra0) % 360.0, math.degrees(dec0)
    c = math.atan(rho)
    dec = math.asin(math.cos(c) * math.sin(dec0) + eta * math.sin(c) * math.cos(dec0) / rho)
    ra = ra0 + math.atan2(xi * math.sin(c), rho * math.cos(dec0) * math.cos(c) - eta * math.sin(dec0) * math.sin(c))
    return math.degrees(ra) % 360.0, math.degrees(dec)


def sky_to_tangent(ra, dec, ra0, dec0):
    ra, dec, ra0, dec0 = map(math.radians, (ra, dec, ra0, dec0))
    cos_c = math.sin(dec0) * math.sin(dec) + math.cos(dec0) * math.cos(dec) * math.cos(ra - ra0)
    xi = math.cos(dec) * math.sin(ra - ra0) / cos_c
    eta = (math.cos(dec0) * math.sin(dec) - math.sin(dec0) * math.cos(dec) * math.cos(ra - ra0)) / cos_c
    return xi, eta


def sky_to_pixel(ra, dec, ra_c, dec_c, scale_arcsec, size):
    """Same convention as build_pn_dataset_halpha.sky_to_pixel (north up, east left)."""
    xi, eta = sky_to_tangent(ra, dec, ra_c, dec_c)
    s = math.radians(scale_arcsec / 3600.0)
    return size / 2.0 - xi / s, size / 2.0 - eta / s


def pixel_to_sky(x, y, ra_c, dec_c, scale_arcsec, size):
    s = math.radians(scale_arcsec / 3600.0)
    return tangent_to_sky((size / 2.0 - x) * s, (size / 2.0 - y) * s, ra_c, dec_c)


def unit_vec(ra, dec):
    ra, dec = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float))
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], -1)


def sep_arcsec(ra1, dec1, ra2, dec2):
    """Angular separation (arcsec), broadcasting."""
    v1, v2 = unit_vec(ra1, dec1), unit_vec(ra2, dec2)
    d = np.linalg.norm(v1 - v2, axis=-1)
    return np.degrees(2 * np.arcsin(np.clip(d / 2, 0, 1))) * 3600.0


def in_field(cfg, l, b, pad=0.0):
    f = cfg["field"]
    lo, hi = f["l_min"] - pad, f["l_max"] + pad
    l = l % 360.0
    if lo < 0 and l > 180:
        l -= 360.0
    return lo <= l <= hi and f["b_min"] - pad <= b <= f["b_max"] + pad


def field_area_deg2(cfg):
    f = cfg["field"]
    return (f["l_max"] - f["l_min"]) * (math.sin(math.radians(f["b_max"])) - math.sin(math.radians(f["b_min"]))) \
        * 180.0 / math.pi


def field_centre(cfg):
    f = cfg["field"]
    return lb_to_radec((f["l_min"] + f["l_max"]) / 2.0, (f["b_min"] + f["b_max"]) / 2.0)


def galactic_name(l, b):
    return f"PNC G{l:07.3f}{b:+07.3f}"


# ------------------------------------------------------------------------------------------------ CSV
def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(v) for k, v in r.items()})
    os.replace(tmp, path)


def _fmt(v):
    if isinstance(v, (float, np.floating)):
        return "" if not np.isfinite(v) else f"{float(v):.10g}"
    return v


def fnum(x, default=float("nan")):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


# ------------------------------------------------------------------------------------------------ tiles
def load_manifest(path, ok_only=True):
    """Tile manifest rows (plan_tiles.py + fetch logs, or make_negative_manifest.py), numeric fields converted."""
    rows = read_csv(path)
    out = []
    for r in rows:
        if ok_only and r.get("status", "ok") != "ok":
            continue
        r = dict(r)
        for k in ("fov_arcsec", "ra_c", "dec_c", "l", "b"):
            r[k] = float(r[k])
        r["size"] = int(float(r["size"]))
        r["scale"] = r["fov_arcsec"] / r["size"]
        out.append(r)
    return out


class TileIndex:
    """Find the tiles that contain a sky position (with a margin), fast enough for ~10^5 tiles x 10^5 positions."""

    def __init__(self, tiles):
        self.tiles = tiles
        self.v = unit_vec([t["ra_c"] for t in tiles], [t["dec_c"] for t in tiles])
        self.half = np.array([t["fov_arcsec"] / 2.0 for t in tiles])

    def containing(self, ra, dec, margin_px=0.0):
        """[(tile index, x, y)] of tiles whose frame holds (ra, dec) at least margin_px from the edge."""
        u = unit_vec(ra, dec)
        cosd = self.v @ u
        # a frame's corner is at most half*sqrt(2) from its centre
        lim = np.cos(np.radians(self.half * 1.415 / 3600.0))
        out = []
        for i in np.nonzero(cosd >= lim)[0]:
            t = self.tiles[i]
            x, y = sky_to_pixel(ra, dec, t["ra_c"], t["dec_c"], t["scale"], t["size"])
            if margin_px <= x <= t["size"] - margin_px and margin_px <= y <= t["size"] - margin_px:
                out.append((int(i), x, y))
        return out


# ------------------------------------------------------------------------------------------------ calibration
def tail_fraction(sorted_scores_asc, s):
    """Fraction (with +1 smoothing) of reference scores >= s."""
    n = len(sorted_scores_asc)
    k = n - np.searchsorted(sorted_scores_asc, s, side="left")
    return (k + 1.0) / (n + 1.0)


def load_thresholds(cfg):
    p = run_dir(cfg) / "thresholds.json"
    if not p.exists():
        sys.exit(f"{p} missing: run thresholds.py first")
    return json.load(open(p))


def combined_score(thr, fam_scores):
    """Mean over families of -log10(fraction of locked-test mimics scoring at least as high). Higher = more PN-like
    than the mimics the models were tested on. Families with no score count as 0 evidence."""
    vals = []
    for f, s in fam_scores.items():
        ref = np.asarray(thr["families"][f]["mimic_scores_sorted"])
        vals.append(-math.log10(tail_fraction(ref, s)) if np.isfinite(s) else 0.0)
    return float(np.mean(vals)) if vals else float("nan")
