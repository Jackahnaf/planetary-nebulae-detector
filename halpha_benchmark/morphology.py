"""
Hand-crafted, interpretable morphology of the H-alpha emission of one object (numpy + scipy only).

All indices are measured on the sky-subtracted H-alpha band in a crop resampled so that the labelled box is 64 px
across (scale-free), inside the nominal nebula radius R = box side / 2.3 (the builder made the box ~1.15 x the
catalogue diameter), unless stated otherwise.

    peak_snr         brightest smoothed pixel inside R, in sky sigmas (how bright / faint the object is)
    concentration    flux inside 0.5 R / flux inside R          (high: centrally concentrated / star-like)
    ring_index       mean in 0.5-1.0 R / mean inside 0.3 R      (> 1: limb-brightened shell or ring)
    asymmetry        sum|I - I rotated 180 deg| / sum|I| inside R (point symmetry, typical of PNe; low = symmetric)
    axis_ratio       minor / major axis from second moments     (1 = round)
    edge_sharpness   mean in 0.8-1.0 R / mean in 1.0-1.3 R      (high: sharp outer edge; ~1: fades into surroundings)
    filling          fraction of pixels inside R above 3 sigma  (how much of the disc the emission fills)
    outer_emission   fraction of pixels in 1.3-2.0 R above 2.5 sigma (9-px smoothing): embedded in extended emission
    gini             Gini coefficient of the positive flux inside R (clumpy / peaked vs uniform)
    central_peak     mean inside 0.12 box sides / mean inside R (a bright central source)
    clumpiness       small-scale structure: positive residual after 5-px smoothing / total flux inside R
"""
import numpy as np
from scipy import ndimage as ndi

import bench_common as B

FEATURES = ["peak_snr", "concentration", "ring_index", "asymmetry", "axis_ratio", "edge_sharpness", "filling",
            "outer_emission", "gini", "central_peak", "clumpiness"]


def _gini(v):
    v = np.sort(v[v > 0])
    if len(v) < 2:
        return np.nan
    n = len(v)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(v) / (n * v.sum()))


def morph_features(rec, out=160, box_px=64):
    rgb = B.load_rgb_u8(rec["path"])
    ha = rgb[..., 0].astype(np.float32) / 255.0
    side_f = rec["box_side_px"]
    x0, y0, x1, y1 = rec["box"]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    crop_side = side_f * out / box_px
    a, tf = B.extract_crop(ha, cx, cy, crop_side, out)
    c = out / 2.0
    yy, xx = np.mgrid[0:out, 0:out]
    r = np.hypot(xx + 0.5 - c, yy + 0.5 - c)
    R = box_px / 2.3
    sm = ndi.uniform_filter(a, 3)
    sky_sel = r > 2.0 * R
    med, sd = B.robust_sky(sm, sky_sel)
    I = (sm - med) / sd
    inR = r < R
    pos = np.clip(I, 0, None)
    f_in = pos[inR].sum() + 1e-9
    big = ndi.uniform_filter(a, 9)
    bmed, bsd = B.robust_sky(big, sky_sel)
    m_core = pos[r < 0.3 * R].mean()
    w = pos * inR
    tot = w.sum() + 1e-9
    mx, my = (w * xx).sum() / tot, (w * yy).sum() / tot
    cxx = (w * (xx - mx) ** 2).sum() / tot
    cyy = (w * (yy - my) ** 2).sum() / tot
    cxy = (w * (xx - mx) * (yy - my)).sum() / tot
    ev = np.linalg.eigvalsh(np.array([[cxx, cxy], [cxy, cyy]]))
    rot = np.rot90(I, 2)
    resid = np.clip(I - ndi.uniform_filter(I, 5), 0, None)
    return dict(
        peak_snr=float(I[inR].max()),
        concentration=float(pos[r < 0.5 * R].sum() / f_in),
        ring_index=float(pos[(r >= 0.5 * R) & inR].mean() / (m_core + 0.1)),
        asymmetry=float(np.abs(I - rot)[inR].sum() / (np.abs(I[inR]).sum() + 1e-9)),
        axis_ratio=float(np.sqrt(max(ev[0], 1e-9) / max(ev[1], 1e-9))),
        edge_sharpness=float((pos[(r >= 0.8 * R) & inR].mean() + 0.1) / (pos[(r >= R) & (r < 1.3 * R)].mean() + 0.1)),
        filling=float((I[inR] > 3).mean()),
        outer_emission=float(((big - bmed) / bsd > 2.5)[(r >= 1.3 * R) & (r < 2.0 * R)].mean()),
        gini=_gini(pos[inR]),
        central_peak=float(pos[r < 0.12 * box_px].mean() / (pos[inR].mean() + 0.1)),
        clumpiness=float(resid[inR].sum() / f_in),
    )
