#!/usr/bin/env python3
"""
STEP 2b (GPU, one SLURM array task per model): each model scans every clean tile ON ITS OWN and writes its proposals.

    python pn_search/scan_models.py --config pn_search/config_search.yaml --model detector
    python pn_search/scan_models.py --config pn_search/config_search.yaml --model main__convnext_tiny
    python pn_search/scan_models.py ... --manifest negatives          # the background calibration set (see README)
    python pn_search/scan_models.py ... --model main__resnet18 --check-dense 40   # dense-vs-exact check on 40 tiles

detector   the final Faster R-CNN (runs_det/.../full/best.pt) on each whole tile, as on its test frames; PN-class boxes
           above scan.detector_floor after the evaluation's class-agnostic NMS.
CNNs       the final models of the locked test run (runs_bench/bench_v2_clean/<model>/test/fold0/best.pt), slid over
           the tile at the window sizes scan.cnn_windows_px (dense scan, see search_torch.py); local maxima of the
           P(PN) map above scan.cnn_floor are proposals.
Output: search_runs/<run>/<manifest>/proposals/<model>.csv (tile, pixel position, box, score, RA/Dec, size).
Work is saved in chunks, so a job that hits the time limit continues where it stopped when resubmitted.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import search_common as S  # noqa: E402
import search_torch as ST  # noqa: E402


def manifest_paths(cfg, which):
    rdir = S.run_dir(cfg)
    if which == "tiles":
        return rdir / "tiles_manifest.csv", rdir / "field"
    return rdir / "negatives_manifest.csv", rdir / "negatives"


def tile_path(rdir, t):
    p = Path(t["file"])
    return str(p if p.is_absolute() else rdir / p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="pn_search/config_search.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--model", help="detector or a CNN name from models.families")
    ap.add_argument("--task", type=int, default=None, help="SLURM array index -> model (order of all_models)")
    ap.add_argument("--manifest", default="tiles", choices=["tiles", "negatives"])
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--check-dense", type=int, default=0, help="only compare dense map vs exact crops on N tiles")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    cfg = S.load_config(args.config, args.set)
    models = S.all_models(cfg)
    name = args.model or models[args.task]
    if name not in models:
        sys.exit(f"unknown model {name}; choose from {models}")
    fam = S.family_of(cfg)[name]
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    rdir = S.run_dir(cfg)
    mpath, odir = manifest_paths(cfg, args.manifest)
    tiles = S.load_manifest(mpath)
    if args.limit:
        tiles = tiles[: args.limit]
    if not tiles:
        sys.exit(f"no clean tiles in {mpath}")
    sc = cfg["scan"]
    print(f"model {name} (family {fam}) on {len(tiles)} {args.manifest} tiles, device {dev}", flush=True)
    cache = ST.TileCache(64)

    if name == "detector":
        det, dcfg = ST.load_detector(cfg["models"]["detector_ckpt"], cfg["models"]["detector_config"], dev)
    else:
        ck = Path(cfg["models"]["bench_runs"]) / name / "test" / "fold0" / "best.pt"
        if not ck.exists():
            sys.exit(f"{ck} not found (final model of the locked test run)")
        m = ST.load_cnn(ck, dev)
        if m["stretch"] not in (None, "none"):
            print(f"NOTE: model uses per-crop stretch '{m['stretch']}'; the dense map is only approximate for it, "
                  f"the exact rescoring handles it")
        if args.check_dense:
            rng = np.random.default_rng(0)
            pick = [tiles[i] for i in rng.choice(len(tiles), min(args.check_dense, len(tiles)), replace=False)]
            r = ST.check_dense(m, [tile_path(rdir, t) for t in pick], cache, dev, sc["cnn_windows_px"])
            print(f"dense map vs exact crop (single view) on {r.get('n')} windows: {r}")
            print("pearson > 0.9 and agreement > 0.9 means the dense map is a good proposal generator; the final "
                  "scores always come from the exact crops.")
            return

    pdir = odir / "proposals" / f"{name}_parts"
    pdir.mkdir(parents=True, exist_ok=True)
    sig = f"{len(tiles)} tiles, first {tiles[0]['tile']}, last {tiles[-1]['tile']}, chunk {args.chunk}"
    sigf = pdir / "_manifest.txt"
    if sigf.exists() and sigf.read_text().strip() != sig:
        sys.exit(f"{pdir} holds parts from a different tile list or chunk size ({sigf.read_text().strip()} vs {sig}). "
                 f"Delete that folder to rescan.")
    sigf.write_text(sig + "\n")
    t0 = time.time()
    for c0 in range(0, len(tiles), args.chunk):
        part = pdir / f"part{c0 // args.chunk:05d}.csv"
        if part.exists():
            continue
        chunk = tiles[c0: c0 + args.chunk]
        rows = []
        bt = max(1, int(sc.get("batch_tiles", 4)))
        for b0 in range(0, len(chunk), bt):
            group = chunk[b0: b0 + bt]
            paths = [tile_path(rdir, t) for t in group]
            if name == "detector":
                res = ST.detector_scan(det, dcfg, paths, dev, sc["detector_floor"], batch=bt)
                props = [[(s, (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0), 0.0) for s, x0, y0, x1, y1 in r]
                         for r in res]
            else:
                sizes = {cache.rgb(p).shape for p in paths}
                if len(sizes) > 1:                       # negatives can mix sizes: one at a time
                    props = [ST.dense_scan_tiles(m, [cache.rgb(p)], sc["cnn_windows_px"], sc["cnn_floor"], dev,
                                                 sc["max_proposals_per_tile"])[0] for p in paths]
                else:
                    props = ST.dense_scan_tiles(m, [cache.rgb(p) for p in paths], sc["cnn_windows_px"],
                                                sc["cnn_floor"], dev, sc["max_proposals_per_tile"])
            for t, pr in zip(group, props):
                for s, x, y, box, win in pr:
                    ra, dec = S.pixel_to_sky(x, y, t["ra_c"], t["dec_c"], t["scale"], t["size"])
                    rows.append(dict(model=name, family=fam, tile=t["tile"], scale_name=t["scale_name"], x=x, y=y,
                                     box_px=box, window_px=win, score=s, ra=ra, dec=dec,
                                     size_arcsec=box * t["scale"]))
        S.write_csv(part, rows, fields=["model", "family", "tile", "scale_name", "x", "y", "box_px", "window_px",
                                        "score", "ra", "dec", "size_arcsec"])
        done = min(c0 + args.chunk, len(tiles))
        el = time.time() - t0
        print(f"  {done}/{len(tiles)} tiles, {len(rows)} proposals in this chunk, {el / 60:.1f} min", flush=True)
    # concatenate
    rows = []
    for p in sorted(pdir.glob("part*.csv")):
        rows += S.read_csv(p)
    out = odir / "proposals" / f"{name}.csv"
    S.write_csv(out, rows, fields=["model", "family", "tile", "scale_name", "x", "y", "box_px", "window_px", "score",
                                   "ra", "dec", "size_arcsec"])
    print(f"wrote {out}: {len(rows)} proposals from {len(tiles)} tiles")


if __name__ == "__main__":
    main()
