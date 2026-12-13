"""
Shared, torch-free code for the PN-vs-mimic classification benchmark on the H-alpha cutouts.

  * records: the detector's annotations (pndet_common.load_records), PN and mimic frames only, enriched with
    survey (IPHAS / VPHAS+), QC verdict, snr, catalogue diameter and its source, object size in arcsec;
  * image handling: channel selection, object-centred crops, the masking controls, augmentation, stretch;
  * synthetic survey defects for the robustness test;
  * metrics with group bootstrap.

Needs pndet_common.py (the detector's helpers) in the same folder or on PYTHONPATH.
"""
import csv
import glob
import math
import os
import random
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from pndet_common import load_config, load_records, radec_to_lb, set_seed  # noqa: F401  (re-exported)

STELLAR_MIMICS = ("symbiotic_star", "post_agb_star")
SURVEY_OVERLAP_L = (25.0, 45.0)        # IPHAS and VPHAS+ overlap around l = 30-40 deg; a buffer is added


# ----------------------------------------------------------------------------------------------- records
def _f(x):
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def survey_by_rule(ra, dec):
    """Same footprint rule the builder uses (build_pn_dataset_halpha.halpha_survey_order); first choice wins."""
    l, b = radec_to_lb(ra, dec)
    if 25 <= l <= 220 and abs(b) <= 7:
        return "iphas"
    if dec <= 6 and abs(b) <= 12:
        return "vphas"
    return "unknown"


def _read_fetch_logs(folders):
    out = {}
    for folder in folders:
        for p in sorted(glob.glob(os.path.join(folder, "fetch_log*.csv"))):
            with open(p, newline="") as f:
                for row in csv.DictReader(f):
                    s = (row.get("survey") or "").strip().lower()
                    if row.get("outcome", "") != "failed" and s:
                        out[row["file"]] = s           # later logs (re-fetches) overwrite earlier ones
    return out


def _read_qc(paths):
    out = {}
    for p in paths or []:
        if not os.path.exists(p):
            continue
        with open(p, newline="") as f:
            for row in csv.DictReader(f):
                out[row["file"]] = dict(qc_verdict=row.get("verdict", "?"), qc_category=row.get("main_category", "?"),
                                        qc_touches_box=row.get("touches_box", "?"))
    return out


def _read_diam_source(path):
    out = {}
    if path and os.path.exists(path):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                out[row["Name"].strip()] = (row.get("diam_source") or "catalog").strip()
    return out


def load_bench_records(cfg, verbose=True):
    cfg = dict(cfg)
    recs = [r for r in load_records(cfg, verbose=verbose) if r["kind"] in ("pn", "mimic")]
    p = cfg["paths"]
    logs = _read_fetch_logs(p["folders"]) if p.get("fetch_logs", True) else {}
    qc = _read_qc(p.get("qc_reports"))
    dsrc = _read_diam_source(p.get("mimic_catalog"))
    n_log = 0
    for r in recs:
        if r["file"] in logs:
            r["survey"] = logs[r["file"]].replace("vphas+", "vphas")
            n_log += 1
        else:
            r["survey"] = survey_by_rule(r["cra"], r["cdec"])
        r.update(qc.get(r["file"], dict(qc_verdict="unknown", qc_category="unknown", qc_touches_box="?")))
        b = r["boxes"][0]
        r["box"] = [float(v) for v in b]
        r["box_side_px"] = float(max(b[2] - b[0], b[3] - b[1]))
        r["pix_arcsec"] = r["fov"] / r["size"]
        r["obj_arcsec"] = r["box_side_px"] * r["pix_arcsec"]
        r["diam_source"] = "catalog" if r["kind"] == "pn" else dsrc.get(r["name"], "unknown")
        r["y"] = 1 if r["kind"] == "pn" else 0
        r["label_sub"] = "pn" if r["kind"] == "pn" else r["subtype"]
    if verbose:
        print(f"bench records: {len(recs)}  {dict(Counter(r['kind'] for r in recs))}")
        print(f"  survey from fetch logs for {n_log}, footprint rule for {len(recs) - n_log}: "
              f"{dict(Counter(r['survey'] for r in recs))}")
        print(f"  QC verdicts: {dict(Counter(r['qc_verdict'] for r in recs))}")
        if not qc:
            print("  NOTE: no qc_report_*.csv found -> the clean/defective ablation cannot be split by QC verdict")
        print(f"  mimic subtypes: {dict(Counter(r['subtype'] for r in recs if r['kind'] == 'mimic'))}")
    return recs


def subtype_classes(records):
    subs = sorted({r["subtype"] for r in records if r["kind"] == "mimic"})
    return ["pn"] + subs


# ----------------------------------------------------------------------------------------------- images
def load_rgb_u8(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def select_channel(rgb, channel):
    """float32 [0,1]; 2-D for halpha / lum, (H, W, 3) for rgb."""
    a = rgb.astype(np.float32) / 255.0
    if channel == "halpha":
        return a[..., 0]
    if channel == "lum":
        return a @ np.array([0.299, 0.587, 0.114], np.float32)
    if channel == "rgb":
        return a
    # two-band ablations (v3): the composite is (R, G, B) = (H-alpha, r, i). The pretrained networks need 3 input channels, so the
    # third is the mean of the two bands (adds no information, avoids an all-zero channel).
    if channel in ("ha_r", "ha_i"):
        second = a[..., 1] if channel == "ha_r" else a[..., 2]
        return np.stack([a[..., 0], second, 0.5 * (a[..., 0] + second)], axis=-1)
    raise ValueError(f"unknown data.channel '{channel}'")


def crop_geometry(box, size, dcfg, rng=None, train=False):
    """Square crop (cx, cy, side) in frame pixels."""
    if dcfg.get("crop", "box") == "frame":
        return size / 2.0, size / 2.0, float(size)
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    side = max(dcfg.get("crop_context", 2.5) * max(x1 - x0, y1 - y0), dcfg.get("crop_min_px", 64))
    if train and rng is not None:
        g = dcfg.get("_aug", {})
        side *= math.exp(rng.uniform(-1, 1) * g.get("scale_jitter", 0.0))
        cx += rng.uniform(-1, 1) * g.get("shift_jitter", 0.0) * side
        cy += rng.uniform(-1, 1) * g.get("shift_jitter", 0.0) * side
    return cx, cy, side


def extract_crop(a, cx, cy, side, out):
    """Square crop of a (H, W[, C]) array around (cx, cy), reflect-padded where it leaves the frame, resized to
    out x out. Returns the crop and the frame->crop transform (offset x0, y0 and scale)."""
    h, w = a.shape[:2]
    x0, y0 = cx - side / 2.0, cy - side / 2.0
    ix0, iy0 = int(math.floor(x0)), int(math.floor(y0))
    n = int(math.ceil(side)) + 1
    pad = max(0, -ix0, -iy0, ix0 + n - w, iy0 + n - h)
    if pad:
        pw = ((pad, pad), (pad, pad)) + (((0, 0),) if a.ndim == 3 else ())
        a = np.pad(a, pw, mode="reflect" if pad < min(h, w) else "edge")
    sub = a[iy0 + pad: iy0 + pad + n, ix0 + pad: ix0 + pad + n]
    chans = [sub] if sub.ndim == 2 else [sub[..., c] for c in range(sub.shape[2])]
    # resample the exact (sub-pixel) window
    fx, fy = x0 - ix0, y0 - iy0
    res = []
    for c in chans:
        im = Image.fromarray(c.astype(np.float32), mode="F")
        im = im.transform((out, out), Image.EXTENT, (fx, fy, fx + side, fy + side), resample=Image.BILINEAR)
        res.append(np.asarray(im, dtype=np.float32))
    crop = res[0] if len(res) == 1 else np.stack(res, -1)
    return crop, (x0, y0, out / side)


def box_in_crop(box, tf):
    x0, y0, s = tf
    return [(box[0] - x0) * s, (box[1] - y0) * s, (box[2] - x0) * s, (box[3] - y0) * s]


def robust_sky(a, mask=None):
    v = a[mask] if mask is not None and mask.any() else a.ravel()
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med))) * 1.4826
    return med, max(mad, 1e-3)


def object_mask(shape, box_c, pad):
    h, w = shape[:2]
    x0, y0, x1, y1 = box_c
    g = pad * max(x1 - x0, y1 - y0)
    yy, xx = np.mgrid[0:h, 0:w]
    return (xx >= x0 - g) & (xx < x1 + g) & (yy >= y0 - g) & (yy < y1 + g)


def apply_mask_control(crop, box_c, mode, pad, rng):
    """Shortcut controls. object: the object (grown box) is replaced by sky noise drawn from the rest of the crop,
    so only the surroundings remain. background: everything outside the grown box is replaced by sky noise, so only
    the object remains. The noise matches the median / robust spread of the replaced sky."""
    if mode in (None, "none"):
        return crop
    m = object_mask(crop.shape, box_c, pad)
    out = crop.copy()
    sel = m if mode == "object" else ~m
    ref = ~m if mode == "object" else ~m
    chans = [None] if crop.ndim == 2 else list(range(crop.shape[2]))
    for c in chans:
        band = out if c is None else out[..., c]
        med, sd = robust_sky(band, ref)
        band[sel] = np.clip(med + sd * rng.standard_normal(int(sel.sum())), 0, 1)
    return out


def stretch(crop, mode):
    if mode in (None, "none"):
        return crop
    if mode == "percentile":
        lo, hi = np.percentile(crop, [0.5, 99.5])
        return np.clip((crop - lo) / max(hi - lo, 1e-6), 0, 1)
    if mode == "asinh":
        med, sd = robust_sky(crop)
        z = np.arcsinh(np.clip(crop - med, 0, None) / (3 * sd))
        return z / max(float(z.max()), 1e-6)
    raise ValueError(mode)


def augment(crop, acfg, rng):
    if acfg.get("rot90", True):
        crop = np.rot90(crop, rng.randint(0, 3), axes=(0, 1))
    if acfg.get("hflip", True) and rng.random() < 0.5:
        crop = crop[:, ::-1]
    if acfg.get("vflip", True) and rng.random() < 0.5:
        crop = crop[::-1]
    crop = np.ascontiguousarray(crop)
    deg = acfg.get("small_rotation_deg", 0)
    if deg:
        ang = rng.uniform(-deg, deg)
        chans = [crop] if crop.ndim == 2 else [crop[..., c] for c in range(crop.shape[2])]
        rot = [np.asarray(Image.fromarray(c, mode="F").rotate(ang, resample=Image.BILINEAR,
                                                                fillcolor=float(np.median(c)))) for c in chans]
        crop = rot[0] if len(rot) == 1 else np.stack(rot, -1)
    b = acfg.get("brightness", 0)
    c = acfg.get("contrast", 0)
    if b or c:
        m = float(crop.mean())
        crop = (crop - m) * (1 + rng.uniform(-c, c)) + m + rng.uniform(-b, b) * 0.25
    g = acfg.get("gamma")
    if g:
        crop = np.clip(crop, 0, 1) ** rng.uniform(g[0], g[1])
    return np.clip(crop, 0, 1).astype(np.float32)


def tta_views(crop):
    """The 8 flips / 90-degree rotations (dihedral group)."""
    out = []
    for k in range(4):
        r = np.rot90(crop, k, axes=(0, 1))
        out += [np.ascontiguousarray(r), np.ascontiguousarray(r[:, ::-1])]
    return out


def prepare(rec, cfg, train=False, rng=None, inject=None, return_meta=False):
    """Full path from file to the model input (H, W) or (H, W, 3) float32, before ImageNet normalisation."""
    d = dict(cfg["data"])
    d["_aug"] = cfg.get("augment", {})
    rng = rng or random.Random(0)
    a = select_channel(load_rgb_u8(rec["path"]), d.get("channel", "halpha"))
    cx, cy, side = crop_geometry(rec["box"], rec["size"], d, rng, train)
    crop, tf = extract_crop(a, cx, cy, side, d.get("input_size", 224))
    bc = box_in_crop(rec["box"], tf)
    nrng = np.random.default_rng(rng.randint(0, 2 ** 31 - 1) if train else zlib.crc32(rec["file"].encode()) % (2 ** 31))
    if inject:
        crop = inject_defect(crop, bc, inject, nrng)
    crop = apply_mask_control(crop, bc, d.get("mask", "none"), d.get("mask_pad", 0.15), nrng)
    crop = stretch(crop, d.get("stretch", "none"))
    if train:
        crop = augment(crop, cfg.get("augment", {}), rng)
    crop = np.clip(crop, 0, 1).astype(np.float32)
    if return_meta:
        return crop, dict(tf=tf, box_c=bc, side=side, cx=cx, cy=cy)
    return crop


# ----------------------------------------------------------------------------------------------- synthetic defects
DEFECT_TYPES = ("nodata_strip", "clipped_block", "seam")


def inject_defect(crop, box_c, kind, rng):
    """Paste a survey-like defect into the crop, kept outside the (grown) object box so the object itself is
    untouched: nodata_strip = flat black strip along one edge; clipped_block = saturated rectangle in a corner;
    seam = background step across the crop outside the object."""
    a = crop.copy()
    h, w = a.shape[:2]
    x0, y0, x1, y1 = box_c
    free = dict(left=max(0, x0) / w, right=max(0, w - x1) / w, top=max(0, y0) / h, bottom=max(0, h - y1) / h)
    side = max(free, key=free.get)
    frac = max(0.05, min(free[side] * 0.8, 0.25))
    n = max(2, int(round(frac * (w if side in ("left", "right") else h))))
    sl = {"left": (slice(None), slice(0, n)), "right": (slice(None), slice(w - n, w)),
          "top": (slice(0, n), slice(None)), "bottom": (slice(h - n, h), slice(None))}[side]
    if kind == "nodata_strip":
        a[sl] = 0.0
    elif kind == "clipped_block":
        bs = max(4, int(0.25 * min(h, w)))
        corners = [(0, 0), (0, w - bs), (h - bs, 0), (h - bs, w - bs)]
        def clash(r, c):
            return not (c + bs <= x0 or c >= x1 or r + bs <= y0 or r >= y1)
        ok = [rc for rc in corners if not clash(*rc)] or corners
        r, c = ok[int(rng.integers(len(ok)))]
        a[r:r + bs, c:c + bs] = 1.0
    elif kind == "seam":
        _, sd = robust_sky(a)
        a[sl] = np.clip(a[sl] + max(0.08, 6 * sd), 0, 1)
    else:
        raise ValueError(kind)
    return a


# ----------------------------------------------------------------------------------------------- near-duplicates
def dhash(a, n=8):
    """Difference hash (n*n bits) of a 2-D float image."""
    im = Image.fromarray(np.asarray(a, np.float32), mode="F").resize((n + 1, n), Image.BILINEAR)
    v = np.asarray(im)
    return np.packbits((v[:, 1:] > v[:, :-1]).ravel())


def hamming(h1, h2):
    return int(np.unpackbits(np.bitwise_xor(h1, h2)).sum())


# ----------------------------------------------------------------------------------------------- metrics
def auc(y, p):
    y, p = np.asarray(y), np.asarray(p, float)
    if len(set(y.tolist())) < 2:
        return float("nan")
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))


def balanced_acc(y, p, thr=0.5):
    y, p = np.asarray(y), np.asarray(p, float)
    pos, neg = y == 1, y == 0
    if not pos.any() or not neg.any():
        return float("nan")
    return float(0.5 * ((p[pos] >= thr).mean() + (p[neg] < thr).mean()))


def recall_at_fpr(y, p, fpr=0.05):
    y, p = np.asarray(y), np.asarray(p, float)
    neg = np.sort(p[y == 0])
    if len(neg) == 0 or not (y == 1).any():
        return float("nan")
    thr = neg[min(len(neg) - 1, int(math.ceil((1 - fpr) * len(neg))))]
    return float((p[y == 1] > thr).mean())


def group_bootstrap(fn, y, p, groups, n=1000, seed=0, extra=None):
    """Percentile 95% interval of fn(y, p) resampling object groups (both crops of an object move together)."""
    y, p, groups = np.asarray(y), np.asarray(p, float), np.asarray(groups)
    if len(y) == 0:
        return float("nan"), float("nan")
    ug, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == i)[0] for i in range(len(ug))]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(ug), len(ug))
        idx = np.concatenate([members[i] for i in pick])
        v = fn(y[idx], p[idx]) if extra is None else fn(y[idx], p[idx], extra[idx])
        if v == v:
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


PRED_META = ["file", "name", "group", "kind", "subtype", "label_sub", "y", "survey", "qc_verdict", "qc_category",
             "snr", "diam", "diam_source", "obj_arcsec", "box_side_px", "fov", "l", "b"]


def pred_row(rec):
    return {k: rec.get(k) for k in PRED_META}


def write_csv(path, rows, fields=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else (f"{v:.6g}" if isinstance(v, float) else v)) for k, v in r.items()})


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))
