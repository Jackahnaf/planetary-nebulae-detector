#!/usr/bin/env python3
"""
Defect detection for the H-alpha (IPHAS / VPHAS+) composites, shared by the builder, the negatives script
and the QC script. Pure numpy (no scipy needed).

The CDS HiPS mosaics behind the H-alpha source are stitched from individual survey fields and CCD chips that
were NOT background-matched, and they have holes. A cutout can therefore contain:

    nodata          pixels with no data (outside the footprint, a missing field, a chip gap). In the JPEG output
                    they come back as a flat fill (black, or a colour such as (255, 0, 254)); in FITS output as NaN.
    fill            8x8 tiles that are exactly constant in all three bands but not black (server fill colour).
    clipped_patch   a large RECTANGULAR block that is flat at 0 or 255 in one or two bands while the other band(s)
                    still show stars. This is one field / chip whose level is far off the rest of the frame, so the
                    server's per-image contrast cut clips it (your first example: blue = i, cyan = r + i).
    seam            a long, straight, sharp step in the background of a band: the edge between two survey fields
                    with different zero points (your second example: the green block and the brighter strip).

find_defects() returns a mask of bad pixels plus per-category numbers; is_defective() applies the thresholds.
choose_shift() picks how far to move the frame so a refetch lands on clean sky while the target stays inside.
"""
import io
import math

import numpy as np

# Thresholds (the builder and the QC use the same defaults, so the QC is a true safety net)
DEFAULT_MAX_BAD_FRAC = 0.005    # reject a frame if more than 0.5% of its pixels are nodata / fill / clipped patch
DEFAULT_MAX_SEAMS = 0           # ... or if it contains any background seam
CATEGORIES = ("nodata", "fill", "clipped_patch", "seam", "line")


# --------------------------------------------------------------------------
# FITS reading (astropy if installed, else a minimal reader that is enough for hips2fits output)
# --------------------------------------------------------------------------
def read_fits_image(buf):
    """Bytes of a single-image FITS file -> float32 array with row 0 = NORTH (same orientation as the JPEG)."""
    try:
        from astropy.io import fits
        with fits.open(io.BytesIO(buf), memmap=False) as hdul:
            data = np.asarray(hdul[0].data, dtype=np.float32)
    except ImportError:
        data = _read_fits_minimal(buf)
    # FITS stores the bottom row first; hips2fits FITS with rotation 0 has north up, so flip to match the JPEG
    return np.ascontiguousarray(np.flipud(data))


def _read_fits_minimal(buf):
    cards, pos = {}, 0
    while True:
        block = buf[pos:pos + 2880]
        if len(block) < 2880:
            raise ValueError("truncated FITS header")
        pos += 2880
        done = False
        for i in range(0, 2880, 80):
            card = block[i:i + 80].decode("ascii", "replace")
            key = card[:8].strip()
            if key == "END":
                done = True
                break
            if card[8:10] == "= ":
                val = card[10:].split("/")[0].strip().strip("'").strip()
                cards[key] = val
        if done:
            break
    bitpix, n1, n2 = int(cards["BITPIX"]), int(cards["NAXIS1"]), int(cards["NAXIS2"])
    dtype = {8: ">u1", 16: ">i2", 32: ">i4", -32: ">f4", -64: ">f8"}[bitpix]
    n = n1 * n2
    raw = np.frombuffer(buf, dtype=dtype, count=n, offset=pos).reshape(n2, n1)
    data = raw.astype(np.float32)
    if bitpix > 0 and "BLANK" in cards:
        data[raw == int(cards["BLANK"])] = np.nan
    data = data * float(cards.get("BSCALE", 1.0)) + float(cards.get("BZERO", 0.0))
    return data


def stretch_like_hips2fits(a, lo_pct=0.5, hi_pct=99.5):
    """Linear stretch between the 0.5 and 99.5 percentiles of the valid pixels (hips2fits' default JPEG cut).
    NaN (no data) becomes 0. Returns uint8."""
    finite = np.isfinite(a)
    if not finite.any():
        return np.zeros(a.shape, np.uint8)
    lo, hi = np.percentile(a[finite], [lo_pct, hi_pct])
    if hi <= lo:
        hi = lo + 1e-6
    u = np.clip((np.where(finite, a, lo) - lo) / (hi - lo), 0.0, 1.0) * 255.0
    return np.round(u).astype(np.uint8)


# --------------------------------------------------------------------------
# Small helpers (numpy only)
# --------------------------------------------------------------------------
def _tiles(a, block):
    h, w = a.shape
    hb, wb = h // block, w // block
    return np.asarray(a)[: hb * block, : wb * block].reshape(hb, block, wb, block).astype(np.float32)


def _label(mask):
    """4-connected components of a small 2-D bool grid. Returns (labels, n)."""
    lab = np.zeros(mask.shape, np.int32)
    n = 0
    h, w = mask.shape
    for i0 in range(h):
        for j0 in range(w):
            if not mask[i0, j0] or lab[i0, j0]:
                continue
            n += 1
            stack = [(i0, j0)]
            lab[i0, j0] = n
            while stack:
                i, j = stack.pop()
                for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                    if 0 <= a < h and 0 <= b < w and mask[a, b] and not lab[a, b]:
                        lab[a, b] = n
                        stack.append((a, b))
    return lab, n


def _px_components(mask):
    """4-connected components of a pixel mask: list of (ys, xs) arrays. Only for sparse masks."""
    ys, xs = np.nonzero(mask)
    pts = set(zip(ys.tolist(), xs.tolist()))
    comps = []
    while pts:
        start = pts.pop()
        stack, cy, cx = [start], [], []
        while stack:
            y, x = stack.pop()
            cy.append(y)
            cx.append(x)
            for q in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if q in pts:
                    pts.remove(q)
                    stack.append(q)
        comps.append((np.array(cy), np.array(cx)))
    return comps


def _px_saturated_blocks(band, level=235, min_area=40, min_side=5, rect=0.78):
    """Rectangular blocks of pixels at >= level (one band stuck at 255). Round star cores fill ~0.6-0.8 of their
    bounding box and are rejected by `rect`; a survey block fills almost all of it. Returns a bool mask."""
    b = np.asarray(band)
    out = np.zeros(b.shape, bool)
    m = b >= level
    if m.sum() < min_area or m.sum() > 60000:               # nothing, or a big region (handled by the tile tests)
        return out
    for cy, cx in _px_components(m):
        if cy.size < min_area:
            continue
        h = cy.max() - cy.min() + 1
        w = cx.max() - cx.min() + 1
        if min(h, w) >= min_side and cy.size / (h * w) >= rect:
            out[cy, cx] = True
    return out


def _big_components(tmask, min_tiles):
    """Keep only connected blocks of at least `min_tiles` tiles."""
    if tmask.sum() < min_tiles:
        return np.zeros_like(tmask)
    lab, n = _label(tmask)
    if n == 0:
        return np.zeros_like(tmask)
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_tiles
    keep[0] = False
    return keep[lab]


def _dilate(mask, r):
    """Square dilation by r pixels (separable running max)."""
    if r <= 0 or not mask.any():
        return mask.copy()
    out = mask.copy()
    for axis in (0, 1):
        m = out
        acc = m.copy()
        for s in range(1, r + 1):
            acc |= np.roll(m, s, axis=axis) & _shift_valid(m.shape, s, axis)
            acc |= np.roll(m, -s, axis=axis) & _shift_valid(m.shape, -s, axis)
        out = acc
    return out


def _erode(mask, r):
    """Square erosion by r tiles; the border of the grid counts as set (a block cut by the frame edge stays whole)."""
    padded = np.pad(~mask, r, mode="constant", constant_values=False)
    return ~_dilate(padded, r)[r:-r, r:-r]


def _shift_valid(shape, s, axis):
    v = np.ones(shape, bool)
    idx = [slice(None)] * 2
    idx[axis] = slice(0, s) if s > 0 else slice(shape[axis] + s, shape[axis])
    v[tuple(idx)] = False
    return v


def _robust_std(x):
    x = np.asarray(x, np.float32).ravel()
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


# --------------------------------------------------------------------------
# Seam (background step) detection
# --------------------------------------------------------------------------
def _seams_vertical(a, strip=32, win=16, gap=2, min_strips=4, k=8.0, floor=3.0, sharp=2.5, consistency=0.33):
    """Vertical seams in one band: x positions where the background jumps sharply and stays jumped, along at
    least `min_strips` consecutive strips of `strip` rows. Returns [(x, row0, row1, step), ...]."""
    a = np.asarray(a, np.float32)
    h, w = a.shape
    ns = h // strip
    if ns < min_strips or w < 2 * (win + gap) + 4:
        return []
    col = np.median(a[: ns * strip].reshape(ns, strip, w), axis=1)                       # ns x w
    from numpy.lib.stride_tricks import sliding_window_view
    m = np.median(sliding_window_view(col, win, axis=1), axis=-1)                         # m[:, j] = median col[:, j:j+win]
    xs = np.arange(win + gap, w - win - gap + 1)
    d = m[:, xs + gap] - m[:, xs - gap - win]                                            # right level - left level
    thr = max(k * _robust_std(d), floor)
    reach = win + 2 * gap
    big = np.abs(d) > thr
    # sharpness: a ramp or a big smooth nebula changes the level over a wide range; a seam does it in one place
    pad = np.pad(np.abs(d), ((0, 0), (reach, reach)), mode="edge")
    neigh = np.maximum(pad[:, : -2 * reach], pad[:, 2 * reach:])
    flag = big & (np.abs(d) > sharp * neigh)
    # keep the local maximum of |d| only
    loc = np.abs(d) >= np.maximum(np.roll(np.abs(d), 1, axis=1), np.roll(np.abs(d), -1, axis=1))
    flag &= loc
    seams = []
    for sign in (1, -1):
        f = flag & (np.sign(d) == sign)
        # allow the seam to wander +-2 px between strips
        fd = f.copy()
        for s in (1, 2):
            fd |= np.roll(f, s, axis=1) | np.roll(f, -s, axis=1)
        used = np.zeros_like(f)
        for kk in range(ns):
            for j in np.nonzero(f[kk] & ~used[kk])[0]:
                k1 = kk
                while k1 + 1 < ns and fd[k1 + 1, j]:
                    k1 += 1
                if k1 - kk + 1 >= min_strips:
                    lo, hi = max(0, j - 2), min(f.shape[1], j + 3)
                    used[kk:k1 + 1, lo:hi] = True
                    # a survey seam has the same step all along; the curved edge of a nebula does not
                    along = np.abs(d[kk:k1 + 1, lo:hi]).max(axis=1)
                    if along.min() < consistency * along.max():
                        continue
                    step = float(np.median(d[kk:k1 + 1, j]))
                    seams.append((int(xs[j]), kk * strip, (k1 + 1) * strip, step))
    return seams


def _merge(seams, tol=12):
    """One seam often shows up at a few neighbouring positions (plateau of the step); keep one per edge."""
    seams = sorted(seams, key=lambda s: (s[3] > 0, s[0], s[1]))
    out = []
    for s in seams:
        for i, o in enumerate(out):
            if (s[3] > 0) == (o[3] > 0) and abs(s[0] - o[0]) <= tol and s[1] <= o[2] and o[1] <= s[2]:
                big = s if abs(s[3]) > abs(o[3]) else o
                out[i] = (big[0], min(s[1], o[1]), max(s[2], o[2]), big[3])
                break
        else:
            out.append(s)
    return out


def _line_rows(a, thr=None, frac=0.6, off=14, max_thick=16):
    """Horizontal bands of 1-14 rows that differ from BOTH neighbourhoods (rows y-off and y+off) across most of the
    width, with the same sign: a readout line or a dark/bright row band. Field-to-field seams are steps (they differ
    from one side only) and are not caught here. thr defaults to 4x the frame's own row-to-row scatter, so it adapts
    to dark and bright frames. Returns list of (row0, row1) inclusive."""
    a = np.asarray(a, np.float32)
    h, w = a.shape
    if h < 2 * off + 1:
        return []
    if thr is None:
        # pixel noise from ADJACENT rows (stars and nebulae are smooth over one row; noise is not)
        d = a[1:] - a[:-1]
        sd = 1.4826 * float(np.median(np.abs(d - np.median(d)))) / np.sqrt(2.0)
        thr = max(4.0, 4.0 * sd)
    cur = a[off:h - off]
    up = a[: h - 2 * off]
    dn = a[2 * off:]
    du, dd = cur - up, cur - dn
    flag_row = np.zeros(h, bool)
    for sign in (1, -1):
        m = ((sign * du > thr) & (sign * dd > thr)).mean(axis=1) >= frac
        flag_row[off:h - off] |= m
    return _runs(flag_row, max_thick)


def _profile_dip_rows(a, off=14, max_thick=16):
    """Rows where the row MEDIAN of one band dips (or rises) across the WHOLE width, relative to the rows 14 px above
    and below. A nebula also raises the median of its own rows, so this is used only when ALL three bands agree
    (find_broadband_rows): a survey row artifact moves all three bands, a nebula moves only H-alpha and r.
    Returns list of (row0, row1)."""
    a = np.asarray(a, np.float32)
    h, w = a.shape
    if h < 2 * off + 1:
        return []
    prof = np.median(a, axis=1)
    dprof = np.diff(prof)
    psd = 1.4826 * float(np.median(np.abs(dprof - np.median(dprof)))) / np.sqrt(2.0)
    pthr = max(6.0, 5.0 * psd)                      # dark quantised sky wobbles by 1-3 levels; real bands are 6+
    flag = np.zeros(h, bool)
    pdu = prof[off:h - off] - prof[: h - 2 * off]
    pdd = prof[off:h - off] - prof[2 * off:]
    for sign in (1, -1):
        flag[off:h - off] |= (sign * pdu > pthr) & (sign * pdd > pthr)
    return _runs(flag, max_thick)


def find_broadband_rows(bands, **kw):
    """Row ranges where every band shows the same full-width dip or rise (see _profile_dip_rows). Returns (row0, row1)."""
    h = np.asarray(bands[0]).shape[0]
    rows_by_band = []
    for b in bands:
        rows = np.zeros(h, bool)
        for r0, r1 in _profile_dip_rows(b, **kw):
            rows[r0:r1 + 1] = True
        rows_by_band.append(rows)
    common = np.logical_and.reduce(rows_by_band)
    return _runs(common, 16)


def _short_streaks(bands, off=4, thr=40, min_len=24, max_thick=3, gap=1, white=200):
    """Short thin line segments (1-3 px thick, >= min_len px long) in any band, horizontal or vertical: the readout /
    bleed streaks that do NOT span the frame (find_lines needs 60% of the width). A segment must differ from the rows
    (columns) `off` px on BOTH sides by > thr with the same sign. Stars are blobs (never min_len long and thin), and
    a diffraction spike through a bright star is skipped: segments that are mostly white in all three bands.
    Returns list of dict(orient, start, end, x0, x1)."""
    out = []
    arrs = [np.asarray(b, np.float32) for b in bands]
    allwhite = (arrs[0] >= white) & (arrs[1] >= white) & (arrs[2] >= white)
    for orient in ("h", "v"):
        for a, wh in zip(arrs, [allwhite] * 3):
            A, W = (a, wh) if orient == "h" else (a.T, wh.T)
            h, w = A.shape
            if h < 2 * off + 1:
                continue
            cur, up, dn = A[off:h - off], A[:h - 2 * off], A[2 * off:]
            for sign in (1, -1):
                f = (sign * (cur - up) > thr) & (sign * (cur - dn) > thr)
                for yi in np.nonzero(f.sum(axis=1) >= min_len)[0]:
                    xs = np.nonzero(f[yi])[0]
                    brk = np.nonzero(np.diff(xs) > gap + 1)[0]
                    starts = np.r_[xs[0], xs[brk + 1]]
                    ends = np.r_[xs[brk], xs[-1]]
                    for x0, x1 in zip(starts, ends):
                        if x1 - x0 + 1 < min_len:
                            continue
                        y = yi + off
                        if W[y, x0:x1 + 1].mean() > 0.5:
                            continue
                        out.append((orient, int(y), int(x0), int(x1)))
    # merge rows of the same segment (thickness <= max_thick)
    merged = []
    for o, y, x0, x1 in sorted(set(out)):
        for m in merged:
            if m["orient"] == o and abs(m["end"] - y) <= 1 and x0 <= m["x1"] and x1 >= m["x0"]:
                m["end"] = y; m["x0"] = min(m["x0"], x0); m["x1"] = max(m["x1"], x1); break
        else:
            merged.append(dict(orient=o, start=y, end=y, x0=x0, x1=x1, band="any"))
    return [m for m in merged if m["end"] - m["start"] + 1 <= max_thick]


def _runs(flag, max_thick):
    runs, y, h = [], 0, len(flag)
    while y < h:
        if flag[y]:
            y0 = y
            while y < h and flag[y]:
                y += 1
            if y - y0 <= max_thick:
                runs.append((y0, y - 1))
        else:
            y += 1
    return runs


def find_lines(band, **kw):
    """Thin horizontal and vertical lines in one band. Returns list of dicts."""
    out = []
    for r0, r1 in _line_rows(band, **kw):
        out.append(dict(orient="h", start=r0, end=r1, band=None))
    for c0, c1 in _line_rows(np.asarray(band).T, **kw):
        out.append(dict(orient="v", start=c0, end=c1, band=None))
    return out


def find_seams(band, **kw):
    """Vertical and horizontal seams of one band. Returns list of dicts."""
    out = []
    for x, r0, r1, step in _merge(_seams_vertical(band, **kw)):
        out.append(dict(orient="v", pos=x, start=r0, end=r1, step=step))
    for y, c0, c1, step in _merge(_seams_vertical(np.asarray(band).T, **kw)):
        out.append(dict(orient="h", pos=y, start=c0, end=c1, step=step))
    return out


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------
def _inside(seam, box, grow=0.25):
    """True if the seam lies entirely within the target box grown by `grow` of its side on each side."""
    x0, y0, x1, y1 = box
    gx, gy = grow * (x1 - x0), grow * (y1 - y0)
    x0, x1, y0, y1 = x0 - gx, x1 + gx, y0 - gy, y1 + gy
    if seam["orient"] == "v":
        return x0 <= seam["pos"] <= x1 and seam["start"] >= y0 - 32 and seam["end"] <= y1 + 32
    return y0 <= seam["pos"] <= y1 and seam["start"] >= x0 - 32 and seam["end"] <= x1 + 32


def find_defects(bands, nanmask=None, target_box=None, block=8, halpha_index=0, seam_halfwidth=8, check_seams=True,
                 patch_min_tiles=16, patch_min_side=4, patch_rect=0.9,
                 fill_min_tiles=8, fill_min_contrast=40, flat_tol=30, sat_level=232, sat_min_tiles=4,
                 sat_min_side=2, sat_rect=0.9, line_thr=None, line_frac=0.6, px_sat=235, px_min_area=40, px_min_side=5):
    """
    bands: three 2-D arrays (H-alpha, r, i) as uint8 (0..255) as they will be saved.
    nanmask: optional bool array, True where the server had no data (from FITS fetches).
    target_box: optional (x0, y0, x1, y1) of the labelled object; a "seam" that lies entirely around the
                object is the object's own edge, not a survey seam, and is ignored.
    Returns dict(mask, bad_frac, seams, n_seams, frac_<category>, touches_border, flat_frac_legacy).
    """
    bands = [np.asarray(b) for b in bands]
    h, w = bands[0].shape
    hb, wb = h // block, w // block
    mask = np.zeros((h, w), bool)
    cat = {c: np.zeros((h, w), bool) for c in CATEGORIES}

    def up(tmask):
        full = np.zeros((h, w), bool)
        full[: hb * block, : wb * block] = np.repeat(np.repeat(tmask, block, 0), block, 1)
        return full

    # 1) server-side no-data (FITS fetches): exact
    if nanmask is not None and nanmask.any():
        cat["nodata"] |= nanmask

    # 2) tiles flat in all three bands (the legacy rule): black -> nodata, anything else -> fill
    tiles = [_tiles(b, block) for b in bands]
    flat_each = [(t.max(axis=(1, 3)) - t.min(axis=(1, 3))) == 0 for t in tiles]
    level = [t[:, 0, :, 0] for t in tiles]
    flat_all = flat_each[0] & flat_each[1] & flat_each[2]
    #    Only LARGE connected blocks count: JPEG compression also flattens single 8x8 tiles of dark, quiet sky
    #    (the old rule counted those too), and a fill colour is far from the sky level by definition.
    black = flat_all & (level[0] == 0) & (level[1] == 0) & (level[2] == 0)
    white = flat_all & (level[0] == 255) & (level[1] == 255) & (level[2] == 255)   # saturated star core: judged in 3)
    # (A fixed brightness test, not "far from this frame's median": a frame that is mostly fill has the fill as its median.)
    off_sky = (np.maximum(np.maximum(level[0], level[1]), level[2]) > fill_min_contrast)
    cat["nodata"] |= up(_big_components(black, fill_min_tiles))
    cat["fill"] |= up(_big_components(flat_all & ~black & ~white & off_sky, fill_min_tiles))
    flat_frac_legacy = float(flat_all.mean())

    # 2b) SATURATED PATCHES after JPEG compression. In the real frames the typical defect is ONE band stuck at
    #     255 (blue block = i; cyan = r + i; red = H-alpha) while the other bands still show sky and stars, so the
    #     colour is not flat, and JPEG leaves ringing of a few grey levels inside the block, so the exact-flat tests
    #     miss it. Rule per band: tiles with mean >= `sat_level` and range <= `flat_tol`, gaps of one tile closed,
    #     forming a block of >= `sat_min_tiles` tiles that fills >= `sat_rect` of its bounding box and is >= `sat_min_side`
    #     tiles on each side (or a long thin stripe). Tiles saturated in all three bands (white star cores, bleed trails) are left out of the
    #     per-band test, because stars are round (fill ~78% of their box) and these blocks are rectangles.
    #     A large all-three-bands block (white) is tested separately.
    hi = [(t.mean(axis=(1, 3)) >= sat_level) & ((t.max(axis=(1, 3)) - t.min(axis=(1, 3))) <= flat_tol) for t in tiles]
    allhi = hi[0] & hi[1] & hi[2]
    jobs = [(hi[bi] & ~allhi, sat_min_tiles) for bi in range(3)] + [(allhi, 3 * sat_min_tiles)]
    for m, min_tiles in jobs:
        if m.sum() < min_tiles // 2:
            continue
        m = _erode(_dilate(m, 1), 1)                               # close one-tile gaps (stars / JPEG noise in the block)
        lab, n = _label(m)
        for c in range(1, n + 1):
            ys, xs = np.nonzero(lab == c)
            bh, bw = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
            if ys.size >= min_tiles and ys.size / (bh * bw) >= sat_rect and \
                    (min(bh, bw) >= sat_min_side or max(bh, bw) >= 16):      # block, or a long stripe 1 tile wide
                cat["clipped_patch"] |= up(_dilate(lab == c, 1))      # +1 tile: edge tiles are mixed, not flat

    # 2c) pixel-level saturated blocks (small blocks, < one 8x8 tile in size)
    #     Only pixels saturated in ONE or TWO bands count: a white pixel (all three bands saturated) is a star core.
    sat3 = np.ones((h, w), bool)
    for b in bands:
        sat3 &= np.asarray(b) >= px_sat
    for bi in range(3):
        only = (np.asarray(bands[bi]) >= px_sat) & ~sat3
        pm = _px_saturated_blocks(np.where(only, 255, 0), level=255, min_area=px_min_area, min_side=px_min_side)
        if pm.any():
            cat["clipped_patch"] |= _dilate(pm, 1)

    # 3) clipped rectangular patches: flat at 0 or 255 in a band, while not flat in all bands
    #    (H-alpha's background is legitimately clipped at 0, so only its 255-flat tiles count)
    for bi in range(3):
        for val in (0, 255):
            if bi == halpha_index and val == 0:
                continue
            t = flat_each[bi] & (level[bi] == val) & ~(flat_all & ~white)
            if t.sum() < patch_min_tiles:
                continue
            lab, n = _label(t)
            for c in range(1, n + 1):
                ys, xs = np.nonzero(lab == c)
                size = ys.size
                bh, bw = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
                if size >= patch_min_tiles and min(bh, bw) >= patch_min_side and size / (bh * bw) >= patch_rect:
                    cat["clipped_patch"] |= up(lab == c)

    # 4) seams
    seams = []
    if check_seams:
        for bi, b in enumerate(bands):
            for s in find_seams(b):
                if target_box is not None and _inside(s, target_box):
                    continue
                s["band"] = ("halpha", "r", "i")[bi]
                seams.append(s)
                if s["orient"] == "v":
                    cat["seam"][s["start"]:s["end"], max(0, s["pos"] - seam_halfwidth): s["pos"] + seam_halfwidth] = True
                else:
                    cat["seam"][max(0, s["pos"] - seam_halfwidth): s["pos"] + seam_halfwidth, s["start"]:s["end"]] = True

    # 5) thin lines (readout / row artifacts): a line that spans the frame is a defect of its own
    lines = []
    if check_seams:
        for bi, b in enumerate(bands):
            for ln in find_lines(b, thr=line_thr, frac=line_frac):
                ln["band"] = ("halpha", "r", "i")[bi]
                lines.append(ln)
                if ln["orient"] == "h":
                    cat["line"][ln["start"]:ln["end"] + 1, :] = True
                else:
                    cat["line"][:, ln["start"]:ln["end"] + 1] = True

    if check_seams:
        for sg in _short_streaks(bands):
            lines.append(sg)
            if sg["orient"] == "h":
                cat["line"][sg["start"]:sg["end"] + 1, sg["x0"]:sg["x1"] + 1] = True
            else:
                cat["line"][sg["x0"]:sg["x1"] + 1, sg["start"]:sg["end"] + 1] = True

    if check_seams:
        for r0, r1 in find_broadband_rows(bands):
            lines.append(dict(orient="h", start=r0, end=r1, band="all"))
            cat["line"][r0:r1 + 1, :] = True

    for c in CATEGORIES:
        mask |= cat[c]
    area = cat["nodata"] | cat["fill"] | cat["clipped_patch"]
    border = np.zeros((h, w), bool)
    border[:block, :] = border[-block:, :] = border[:, :block] = border[:, -block:] = True
    res = dict(mask=mask, bad_frac=float(area.mean()), seams=seams, n_seams=len(seams),
               lines=lines, n_lines=len(lines),
               touches_border=bool((mask & border).any()), flat_frac_legacy=flat_frac_legacy)
    for c in CATEGORIES:
        res[f"frac_{c}"] = float(cat[c].mean())
    return res


def is_defective(rep, max_bad_frac=DEFAULT_MAX_BAD_FRAC, max_seams=DEFAULT_MAX_SEAMS):
    # a rectangular saturated patch is judged by its shape, so it counts however small it is
    return (rep["bad_frac"] > max_bad_frac or rep["n_seams"] > max_seams or rep["frac_clipped_patch"] > 0
            or rep["n_lines"] > 0)


def describe(rep):
    parts = [f"{c} {100 * rep['frac_' + c]:.1f}%" for c in ("nodata", "fill", "clipped_patch") if rep["frac_" + c] > 0]
    if rep["n_seams"]:
        parts.append(f"{rep['n_seams']} seam(s) in " + ",".join(sorted({s['band'] for s in rep['seams']})))
    if rep.get("n_lines"):
        parts.append(f"{rep['n_lines']} thin line(s)")
    return "; ".join(parts) or "clean"


def main_category(rep):
    """Single label for reporting: the category covering the most pixels (seams count if nothing else)."""
    best = max(("nodata", "fill", "clipped_patch"), key=lambda c: rep["frac_" + c])
    if rep["frac_" + best] > 0:
        return best
    if rep.get("n_lines"):
        return "line"
    return "seam" if rep["n_seams"] else "clean"


def box_overlap(rep, box, pad=4):
    """True if the defect mask touches the target box (x0, y0, x1, y1) in pixels."""
    if box is None:
        return False
    h, w = rep["mask"].shape
    x0, y0, x1, y1 = (int(math.floor(box[0])) - pad, int(math.floor(box[1])) - pad,
                      int(math.ceil(box[2])) + pad, int(math.ceil(box[3])) + pad)
    return bool(rep["mask"][max(0, y0):min(h, y1), max(0, x0):min(w, x1)].any())


# --------------------------------------------------------------------------
# Recovery: where to move the frame so the defect falls outside it
# --------------------------------------------------------------------------
def choose_shift(mask, box=None, edge_margin=8, rng=None, step=8, clearance=16, max_shift=None):
    """
    Frame-shift (dx, dy) in pixels, i.e. the new frame's centre is the old centre + (dx, dy), such that
      * no known defect pixel (dilated by `clearance`) falls inside the new frame, and
      * the target box (if given) stays inside the new frame with `edge_margin` px to spare.
    Prefers the smallest shift (keeps the frame as close as possible to the planned one); ties broken at random.
    Returns None if no such shift exists (e.g. the defect covers the target itself).
    """
    h, w = mask.shape
    bad = _dilate(mask, clearance)
    if box is not None and bad[max(0, int(box[1])):int(math.ceil(box[3])), max(0, int(box[0])):int(math.ceil(box[2]))].any():
        return None                                     # the target itself is in the defect: shifting cannot help
    # integral image for O(1) window counts
    ii = np.zeros((h + 1, w + 1), np.int64)
    ii[1:, 1:] = bad.cumsum(0).cumsum(1)

    def count(x0, y0):                                  # defects inside window [x0, x0+w) x [y0, y0+h) of old frame
        a0, a1 = max(0, x0), min(w, x0 + w)
        b0, b1 = max(0, y0), min(h, y0 + h)
        if a1 <= a0 or b1 <= b0:
            return 0
        return ii[b1, a1] - ii[b0, a1] - ii[b1, a0] + ii[b0, a0]

    if box is not None:
        dx_lo, dx_hi = box[2] - (w - edge_margin), box[0] - edge_margin
        dy_lo, dy_hi = box[3] - (h - edge_margin), box[1] - edge_margin
    else:
        lim = max_shift if max_shift is not None else w // 2
        dx_lo, dx_hi, dy_lo, dy_hi = -lim, lim, -lim, lim
    def axis(lo, hi):
        lo, hi = int(math.ceil(lo)), int(math.floor(hi))
        if hi < lo:
            return []
        return sorted(set(range(lo - lo % step + step if lo % step else lo, hi + 1, step)) | {lo, hi})

    cands = []
    for dx in axis(dx_lo, dx_hi):
        for dy in axis(dy_lo, dy_hi):
            if (dx, dy) == (0, 0):
                continue
            if count(dx, dy) == 0:
                jitter = rng.random() if rng is not None else 0.0
                cands.append((math.hypot(dx, dy) + jitter, dx, dy))
    if not cands:
        return None
    cands.sort()
    return cands[0][1], cands[0][2]
