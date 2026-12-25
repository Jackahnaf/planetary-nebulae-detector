#!/usr/bin/env python3
"""
Run a trained detector on new images (e.g. survey tiles cut with the same pixel scale as training).

    python predict.py --checkpoint runs/frcnn_v1/full/best.pt --images my_tiles/ --fov-arcsec 256 \
                      --threshold 0.62 --out predictions/ --viz

Writes predictions/detections.csv (every detection above the score floor, with a 'candidate' flag for
PN calls above --threshold) and, with --viz, annotated PNGs. If --fov-arcsec is given it also reports
PN candidates per square degree for the tiles (assumes the tiles do not overlap).
The images must be prepared like the training data: 512x512, ~0.5 arcsec/pixel (256 arcsec across).
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import pndet_metrics as M
import pndet_torch as T
from pndet_common import load_config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--images", required=True, help="folder of .jpg/.png images")
    ap.add_argument("--threshold", type=float, required=True, help="PN score threshold (from threshold.json)")
    ap.add_argument("--fov-arcsec", type=float, default=None)
    ap.add_argument("--out", default="predictions")
    ap.add_argument("--viz", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    device = T.get_device(args.device)
    paths = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not paths:
        raise SystemExit(f"no images found in {args.images}")
    recs = [dict(path=str(p), file=p.name, boxes=np.zeros((0, 4), np.float32), labels=np.zeros(0, np.int64))
            for p in paths]
    model, _ = T.load_model_from_checkpoint(args.checkpoint, cfg, device)
    results = M.prepare_results(T.predict(model, recs, cfg, device), cfg)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n_cand = 0
    with open(out / "detections.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "class", "score", "x0", "y0", "x1", "y1", "pn_candidate"])
        for rec, res in zip(recs, results):
            im = Image.open(rec["path"]).convert("RGB") if args.viz else None
            for b, s, l in zip(res["boxes"], res["scores"], res["labels"]):
                cand = int(l == 1 and s >= args.threshold)
                n_cand += cand
                w.writerow([rec["file"], "pn" if l == 1 else "mimic", f"{s:.4f}", *[f"{x:.1f}" for x in b], cand])
                if im is not None and s >= args.threshold:
                    d = ImageDraw.Draw(im)
                    col = (60, 255, 60) if l == 1 else (255, 120, 255)
                    d.rectangle([*map(float, b)], outline=col, width=2)
                    d.text((float(b[0]) + 2, max(0.0, float(b[1]) - 12)), f"{'pn' if l == 1 else 'mimic'} {s:.2f}", fill=col)
            if im is not None:
                im.save(out / f"{Path(rec['file']).stem}_pred.png")
    print(f"{len(recs)} images, {n_cand} PN candidates at threshold {args.threshold}")
    if args.fov_arcsec:
        area = len(recs) * (args.fov_arcsec / 3600.0) ** 2
        print(f"area {area:.3f} deg^2 -> {n_cand / area:.2f} PN candidates per square degree")
    print(f"wrote {out / 'detections.csv'}")


if __name__ == "__main__":
    main()
