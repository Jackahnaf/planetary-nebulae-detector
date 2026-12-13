#!/usr/bin/env python3
"""
Where does the classifier look? Grad-CAM on held-out images, quantified per image region.

    python gradcam_cls.py --run runs_bench/bench_v1/main__convnext_tiny/cv/fold0
    (run it for fold0..3 to cover every dev image once; analyze_bench.py pools the results)

For every held-out image the H-alpha crop is split into exclusive regions (in this priority order):
    artifact    survey defects found by halpha_defects.find_defects (no-data, fill, clipped patch, seam, line) and
                reflect-padding where the crop runs past the frame edge
    central     disc at the object centre, radius max(2.5 px, 0.12 x box side)  -- where a central star sits
    boundary    a band (about 5 % of the box side) along the edge of the object's emission mask
    shell       the rest of the object's emission (rim, shell, lobes), inside the boundary
    stars       compact bright sources outside the object (field stars)
    diffuse     faint extended emission outside the object (9x9-smoothed H-alpha > sky + 2.5 sigma of that map)
    background  everything else
The object emission mask is the smoothed H-alpha above sky + 3 sigma within 0.6 box sides of the centre (holes
filled); if nothing is found (faint / star-like objects) the nominal disc of the catalogue diameter is used and
the row is flagged obj_from_catalog=1.

Per image and region it writes the share of the CAM energy, the share of the area, and their ratio (enrichment:
1 = the model looks there as much as chance, > 1 = it prefers that region). It also runs a deletion check
(faithfulness): the top-20 % CAM pixels, and as a control a random 20 %, are replaced by sky noise and the drop
in the predicted class probability is recorded. CAM that tracks real evidence gives drop_top >> drop_random.

Outputs in the run folder: cam_regions.csv, cam_examples/ (overlays of correct / wrong PNe and mimics).
"""
import argparse
import random
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi

import bench_common as B
import bench_torch as T

REGIONS = ["artifact", "central", "boundary", "shell", "stars", "diffuse", "background"]
COLORS = {"artifact": (1, 0, 0), "central": (1, 1, 0), "boundary": (0, 1, 1), "shell": (0, 0.6, 1),
          "stars": (1, 0.5, 0), "diffuse": (0.5, 1, 0.5), "background": (0.15, 0.15, 0.15)}


def padding_mask(meta, frame_size, out):
    x0, y0, s = meta["tf"]
    xs = x0 + (np.arange(out) + 0.5) / s
    ys = y0 + (np.arange(out) + 0.5) / s
    return ((ys[:, None] < 0) | (ys[:, None] >= frame_size)) | ((xs[None, :] < 0) | (xs[None, :] >= frame_size))


def defect_mask_crop(rec, meta, out):
    try:
        import halpha_defects as hd
    except ImportError:
        return np.zeros((out, out), bool)
    rgb = B.load_rgb_u8(rec["path"])
    rep = hd.find_defects([rgb[..., 0], rgb[..., 1], rgb[..., 2]], target_box=rec["box"])
    m = rep["mask"].astype(np.float32)
    mc, _ = B.extract_crop(m, meta["cx"], meta["cy"], meta["side"], out)
    return mc > 0.5


def region_map(ha, box_c, artifact, diam_px_crop):
    h, w = ha.shape
    x0, y0, x1, y1 = box_c
    side = max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy)
    sm = ndi.uniform_filter(ha, 3)
    grown = B.object_mask(ha.shape, box_c, 0.15)
    med, sd = B.robust_sky(sm, ~grown & ~artifact)
    emis3 = (sm > med + 3 * sd) & (r < 0.6 * side)
    lab, n = ndi.label(emis3)
    obj = np.zeros_like(emis3)
    for k in range(1, n + 1):
        comp = lab == k
        if comp.sum() >= 4 and r[comp].min() < 0.5 * side:
            obj |= comp
    obj = ndi.binary_fill_holes(obj)
    from_cat = False
    if obj.sum() < 6:
        obj = r < max(2.0, 0.5 * (diam_px_crop or side / 1.15))
        from_cat = True
    lab_map = np.full(ha.shape, REGIONS.index("background"), np.int8)
    width = max(2, int(round(0.05 * side)))
    boundary = ndi.binary_dilation(obj, iterations=width // 2 + 1) & ~ndi.binary_erosion(obj, iterations=width // 2 + 1)
    central = r < max(2.5, 0.12 * side)
    shell = obj & ~boundary & ~central
    near = ndi.binary_dilation(obj, iterations=width + 2)
    bright = (sm > med + 8 * sd) & ~near
    stars = ndi.binary_dilation(bright, iterations=1)
    big = ndi.uniform_filter(ha, 9)                # faint extended light: smoothed on a larger scale
    bmed, bsd = B.robust_sky(big, ~grown & ~artifact & ~stars)
    diffuse = (big > bmed + 2.5 * bsd) & ~near & ~stars
    # lowest priority first, so higher ones overwrite
    for name, m in [("diffuse", diffuse), ("stars", stars), ("shell", shell), ("boundary", boundary),
                    ("central", central), ("artifact", artifact)]:
        lab_map[m] = REGIONS.index(name)
    return lab_map, from_cat


def sky_fill(x_np, sel, rng):
    out = x_np.copy()
    if out.ndim == 2:
        med, sd = B.robust_sky(out, ~sel)
        out[sel] = np.clip(med + sd * rng.standard_normal(int(sel.sum())), 0, 1)
    else:
        for c in range(out.shape[2]):
            med, sd = B.robust_sky(out[..., c], ~sel)
            out[..., c][sel] = np.clip(med + sd * rng.standard_normal(int(sel.sum())), 0, 1)
    return out


def overlay(path, crop, cam, lab, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = crop if crop.ndim == 2 else crop[..., 0]
    fig, ax = plt.subplots(1, 3, figsize=(9, 3.2))
    ax[0].imshow(g, cmap="gray", origin="upper")
    ax[1].imshow(g, cmap="gray")
    ax[1].imshow(cam / cam.max(), cmap="jet", alpha=0.45)
    rgb = np.array([COLORS[n] for n in REGIONS])[lab]
    ax[2].imshow(rgb)
    for a in ax:
        a.axis("off")
    ax[0].set_title(title, fontsize=8)
    ax[1].set_title("Grad-CAM", fontsize=8)
    ax[2].set_title("regions: " + " ".join(f"{n}" for n in REGIONS[:6]), fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="fold folder with best.pt and predictions.csv")
    ap.add_argument("--config", default="config_bench.yaml", help="only paths are read from it")
    ap.add_argument("--max-images", type=int, default=0, help="0 = all held-out images")
    ap.add_argument("--examples", type=int, default=12, help="overlays saved per (class, correct/wrong)")
    ap.add_argument("--delete-frac", type=float, default=0.2)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    run = Path(args.run)
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, cfg, classes = T.load_checkpoint(run / "best.pt", dev)
    model.eval()
    pcfg = B.load_config(args.config)
    cfg["paths"] = pcfg["paths"]                       # the checkpoint's config, but paths from this folder
    recs = {r["file"]: r for r in B.load_bench_records(cfg, verbose=False)}
    preds = B.read_csv(run / "predictions.csv")
    if args.max_images:
        random.Random(0).shuffle(preds)
        preds = preds[: args.max_images]
    cam = T.GradCAM(model)
    out_rows, n_ex = [], {}
    exdir = run / "cam_examples"
    exdir.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    S = cfg["data"].get("input_size", 224)
    hcfg = dict(cfg, data=dict(cfg["data"], channel="halpha", mask="none", stretch="none"))
    for k, pr in enumerate(preds):
        r = recs.get(pr["file"])
        if r is None:
            continue
        crop, meta = B.prepare(r, cfg, return_meta=True)
        ha, _ = B.prepare(r, hcfg, return_meta=True)
        art = defect_mask_crop(r, meta, S) | padding_mask(meta, r["size"], S)
        diam_px = (r["diam"] or 0) / r["pix_arcsec"] * meta["tf"][2] if r.get("diam") else None
        lab, from_cat = region_map(ha, meta["box_c"], art, diam_px)
        x = T.to_tensor(crop)[None].to(dev)
        with torch.no_grad():
            lo = model(x)
        p_pn, prob = T.pn_prob(lo, classes)
        pred_idx = int(prob.argmax(1))
        c, _ = cam(x.clone(), pred_idx)
        p_pred = float(prob[0, pred_idx])
        # deletion check
        nsel = int(args.delete_frac * c.size)
        top = np.zeros(c.size, bool)
        top[np.argsort(c.ravel())[::-1][:nsel]] = True
        rnd = np.zeros(c.size, bool)
        rnd[rng.choice(c.size, nsel, replace=False)] = True
        drops = []
        for sel in (top.reshape(c.shape), rnd.reshape(c.shape)):
            xd = T.to_tensor(sky_fill(crop, sel, rng))[None].to(dev)
            with torch.no_grad():
                _, pd = T.pn_prob(model(xd), classes)
            drops.append(p_pred - float(pd[0, pred_idx]))
        pred_pn = (classes[pred_idx] == "pn") if classes else pred_idx == 1
        row = dict(file=r["file"], kind=r["kind"], subtype=r["subtype"], y=r["y"], p_pn=float(p_pn),
                   pred="pn" if pred_pn else "mimic", correct=int(pred_pn == (r["y"] == 1)),
                   diam=r.get("diam"), snr=r.get("snr"), survey=r["survey"], qc_verdict=r["qc_verdict"],
                   obj_from_catalog=int(from_cat), drop_top=drops[0], drop_random=drops[1])
        for i, name in enumerate(REGIONS):
            m = lab == i
            a = float(m.mean())
            e = float(c[m].sum())
            row[f"area_{name}"], row[f"cam_{name}"] = a, e
            row[f"enrich_{name}"] = e / a if a > 0 else None
        row["dominant"] = REGIONS[int(np.argmax([row[f"cam_{n}"] for n in REGIONS]))]
        out_rows.append(row)
        key = (r["kind"], row["correct"])
        if n_ex.get(key, 0) < args.examples:
            n_ex[key] = n_ex.get(key, 0) + 1
            overlay(exdir / f"{r['kind']}_{'ok' if row['correct'] else 'wrong'}_{Path(r['file']).stem}.png", crop, c,
                    lab, f"{r['subtype']}  P(PN)={float(p_pn):.2f}")
        if (k + 1) % 200 == 0:
            print(f"  {k + 1}/{len(preds)}", flush=True)
    cam.close()
    B.write_csv(run / "cam_regions.csv", out_rows)
    # short summary
    import collections
    print(f"\n{len(out_rows)} images -> {run / 'cam_regions.csv'}")
    for kind in ("pn", "mimic"):
        rs = [x for x in out_rows if x["kind"] == kind]
        if not rs:
            continue
        print(f"{kind}: " + "  ".join(f"{n} {np.mean([x[f'cam_{n}'] for x in rs]):.2f}"
                                      f"(x{np.nanmean([x[f'enrich_{n}'] or np.nan for x in rs]):.1f})" for n in REGIONS))
        print(f"   deletion: top-CAM drop {np.mean([x['drop_top'] for x in rs]):.3f} vs random "
              f"{np.mean([x['drop_random'] for x in rs]):.3f};  dominant: {dict(collections.Counter(x['dominant'] for x in rs))}")


if __name__ == "__main__":
    main()
