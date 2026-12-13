"""
Shared, torch-free helpers: config, annotation loading, sky geometry, box geometry.

Everything the metrics and the split code need lives here, so they can run (and be
tested) on a machine without PyTorch.
"""
import copy
import csv
import math
import os
import random
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

# torchvision reserves label 0 for background
LABEL_OF_KIND = {"pn": 1, "mimic": 2}
KIND_OF_LABEL = {1: "pn", 2: "mimic"}
KIND_OF_CLASS_COL = {"0": "pn", "1": "mimic", "": "background"}


# --------------------------------------------------------------------------- config
def load_config(path="config.yaml", overrides=None):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got '{item}'")
        key, val = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# --------------------------------------------------------------------------- sky geometry
_RA_NGP, _DEC_NGP, _L_NCP = map(math.radians, (192.85948, 27.12825, 122.93192))


def radec_to_lb(ra_deg, dec_deg):
    ra, dec = math.radians(ra_deg), math.radians(dec_deg)
    sin_b = (math.sin(dec) * math.sin(_DEC_NGP)
             + math.cos(dec) * math.cos(_DEC_NGP) * math.cos(ra - _RA_NGP))
    b = math.asin(max(-1.0, min(1.0, sin_b)))
    y = math.cos(dec) * math.sin(ra - _RA_NGP)
    x = math.sin(dec) * math.cos(_DEC_NGP) - math.cos(dec) * math.sin(_DEC_NGP) * math.cos(ra - _RA_NGP)
    l = _L_NCP - math.atan2(y, x)
    return math.degrees(l) % 360.0, math.degrees(b)


def tangent_to_sky(xi, eta, ra0, dec0):
    """Inverse gnomonic projection: tangent-plane offsets (rad) -> (ra, dec) in degrees."""
    ra0, dec0 = math.radians(ra0), math.radians(dec0)
    rho = math.hypot(xi, eta)
    if rho == 0:
        return math.degrees(ra0), math.degrees(dec0)
    c = math.atan(rho)
    dec = math.asin(math.cos(c) * math.sin(dec0) + eta * math.sin(c) * math.cos(dec0) / rho)
    ra = ra0 + math.atan2(xi * math.sin(c),
                          rho * math.cos(dec0) * math.cos(c) - eta * math.sin(dec0) * math.sin(c))
    return math.degrees(ra) % 360.0, math.degrees(dec)


def sky_to_pixel(ra, dec, ra0, dec0, scale_arcsec, size):
    """Gnomonic projection of (ra, dec) onto a north-up, east-left image centred on (ra0, dec0)."""
    ra, dec, ra0, dec0 = map(math.radians, (ra, dec, ra0, dec0))
    dra = ra - ra0
    cos_c = math.sin(dec0) * math.sin(dec) + math.cos(dec0) * math.cos(dec) * math.cos(dra)
    xi = math.cos(dec) * math.sin(dra) / cos_c
    eta = (math.cos(dec0) * math.sin(dec) - math.sin(dec0) * math.cos(dec) * math.cos(dra)) / cos_c
    scale = math.radians(scale_arcsec / 3600.0)
    return size / 2.0 - xi / scale, size / 2.0 - eta / scale


def frame_center(kind, ra, dec, fov_arcsec, size, box):
    """
    Sky position of the image centre.
    Background frames store their centre directly. For PN / mimic frames the annotation
    holds the OBJECT's position, and the box centre says where in the frame it landed,
    so the centre is recovered by undoing that offset (then refined so that projecting the
    object from the recovered centre lands exactly on the box centre).
    """
    if kind == "background" or box is None:
        return ra, dec
    scale_arcsec = fov_arcsec / size
    scale_rad = math.radians(scale_arcsec / 3600.0)
    cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
    xi_c, eta_c = (cx - size / 2.0) * scale_rad, (cy - size / 2.0) * scale_rad
    cra, cdec = tangent_to_sky(xi_c, eta_c, ra, dec)
    for _ in range(4):
        px, py = sky_to_pixel(ra, dec, cra, cdec, scale_arcsec, size)
        xi_c += (cx - px) * scale_rad
        eta_c += (cy - py) * scale_rad
        cra, cdec = tangent_to_sky(xi_c, eta_c, ra, dec)
    return cra, cdec


def _wrap180(d):
    return (d + 180.0) % 360.0 - 180.0


def frame_overlap_deg2(a, b):
    """Overlap area of two north-up square frames (flat-sky approximation; frames are tiny)."""
    dec_mean = math.radians((a["cdec"] + b["cdec"]) / 2.0)
    dx = _wrap180(b["cra"] - a["cra"]) * math.cos(dec_mean)
    dy = b["cdec"] - a["cdec"]
    ha, hb = a["fov"] / 7200.0, b["fov"] / 7200.0
    ow = min(ha, dx + hb) - max(-ha, dx - hb)
    oh = min(ha, dy + hb) - max(-ha, dy - hb)
    return max(0.0, ow) * max(0.0, oh)


def group_areas(records):
    """
    Sky area (deg^2) covered by each object group. Two crops of the same object overlap, so
    the area is the sum of frame areas minus their pairwise overlaps, not simply the sum.
    """
    by_group = {}
    for r in records:
        by_group.setdefault(r["group"], []).append(r)
    out = {}
    for g, rs in by_group.items():
        area = sum(r["area_deg2"] for r in rs)
        for i in range(len(rs)):
            for j in range(i + 1, len(rs)):
                area -= frame_overlap_deg2(rs[i], rs[j])
        out[g] = area
    return out


def total_area(records):
    return float(sum(group_areas(records).values()))


# --------------------------------------------------------------------------- box geometry
def rot90_boxes(boxes, k, size):
    """Boxes (n,4) xyxy after rotating a size x size image k*90 degrees counter-clockwise
    (matches np.rot90 / torch.rot90 on an H,W image)."""
    b = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    for _ in range(k % 4):
        x0, y0, x1, y1 = b[:, 0].copy(), b[:, 1].copy(), b[:, 2].copy(), b[:, 3].copy()
        b[:, 0], b[:, 1], b[:, 2], b[:, 3] = y0, size - x1, y1, size - x0
    return b


def hflip_boxes(boxes, size):
    b = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    b[:, [0, 2]] = size - b[:, [2, 0]]
    return b


def vflip_boxes(boxes, size):
    b = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    b[:, [1, 3]] = size - b[:, [3, 1]]
    return b


# --------------------------------------------------------------------------- annotations
def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _make_record(row, folder, cfg, problems):
    kind = KIND_OF_CLASS_COL.get((row.get("class") or "").strip())
    if kind is None:
        problems[f"unknown class value '{row.get('class')}'"] += 1
        return None
    fn = row["file"]
    path = folder / "images" / fn
    if cfg["data"].get("check_images", True) and not path.exists():
        problems["annotation without image file (skipped)"] += 1
        return None
    size = _f(row.get("img_size"))
    fov = _f(row.get("fov_arcsec"))
    ra, dec = _f(row.get("ra")), _f(row.get("dec"))
    if None in (size, fov, ra, dec):
        problems["missing img_size / fov_arcsec / ra / dec (skipped)"] += 1
        return None
    size = int(size)
    box = None
    if kind != "background":
        vals = [_f(row.get(k)) for k in ("x0", "y0", "x1", "y1")]
        if None in vals:
            problems["object row without a box (skipped)"] += 1
            return None
        box = np.clip(np.array(vals, dtype=np.float32), 0, size)
        if box[2] <= box[0] or box[3] <= box[1]:
            problems["degenerate box (skipped)"] += 1
            return None
    cra, cdec = frame_center(kind, ra, dec, fov, size, box)
    l, b = radec_to_lb(cra, cdec)
    name = row.get("name") or Path(fn).stem
    return dict(
        file=fn, path=str(path), folder=str(folder), name=name, kind=kind,
        subtype=(row.get("subtype") or kind).strip() or kind,
        source=(row.get("source") or "?").strip(), size=size, fov=fov,
        ra=ra, dec=dec, cra=cra, cdec=cdec, l=l, b=b,
        diam=_f(row.get("diam_arcsec")),
        group=f"{kind}:{name}", area_deg2=(fov / 3600.0) ** 2,
        boxes=(box.reshape(1, 4) if box is not None else np.zeros((0, 4), np.float32)),
        labels=(np.array([LABEL_OF_KIND[kind]], dtype=np.int64) if box is not None
                else np.zeros((0,), np.int64)),
    )


def load_records(cfg, verbose=True):
    """Read every annotations*.csv in the configured folders. Nothing is dropped silently:
    each skipped row is counted and reported."""
    recs, seen, problems = [], set(), Counter()
    for folder in cfg["paths"]["folders"]:
        fdir = Path(folder)
        csvs = sorted(fdir.glob("annotations*.csv"))
        if not csvs:
            raise FileNotFoundError(f"No annotations*.csv found in '{folder}'")
        for p in csvs:
            with open(p, newline="") as f:
                for row in csv.DictReader(f):
                    fn = row["file"]
                    if fn in seen:
                        problems["duplicate file name (first one kept)"] += 1
                        continue
                    seen.add(fn)
                    rec = _make_record(row, fdir, cfg, problems)
                    if rec is not None:
                        recs.append(rec)
    recs.sort(key=lambda r: r["file"])
    det_path = cfg["paths"].get("detectability")
    snr = {}
    if det_path and os.path.exists(det_path):
        with open(det_path, newline="") as f:
            for row in csv.DictReader(f):
                v = _f(row.get("snr"))
                snr[row["file"]] = v if v == v else None
    for r in recs:
        r["snr"] = snr.get(r["file"])
    if verbose:
        if det_path:
            print(f"detectability: {'loaded ' + str(len(snr)) + ' values from ' + det_path if snr else det_path + ' not found (run detectability.py to enable recall-by-visibility)'}")
        kinds = Counter(r["kind"] for r in recs)
        print(f"Loaded {len(recs)} images: {dict(kinds)}")
        for k, v in problems.items():
            print(f"  NOTE: {k}: {v}")
    return recs
