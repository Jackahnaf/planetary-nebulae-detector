#!/usr/bin/env python3
"""
STEP 1a (login node, seconds): lay out the overlapping tiles that cover the search field, at every pixel scale.

    python pn_search/plan_tiles.py --config pn_search/config_search.yaml

Writes search_runs/<run>/tiles_plan.csv (one row per tile: id, scale, centre RA/Dec and l/b, field of view, file name)
and prints the number of tiles and hips2fits requests per scale, so the fetch cost is known before anything runs.

Tiles are laid on a square grid in the tangent plane at the field centre (so neighbours overlap evenly), and each tile
is requested north-up at its own centre, exactly like a training frame (build_pn_dataset_halpha.py). A tile is kept if
any part of it can fall inside the field.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import search_common as S  # noqa: E402


def plan(cfg):
    f = cfg["field"]
    ra0, dec0 = S.field_centre(cfg)
    # field outline in the tangent plane
    ls = np.linspace(f["l_min"], f["l_max"], 41)
    bs = np.linspace(f["b_min"], f["b_max"], 41)
    edge = [(l, f["b_min"]) for l in ls] + [(l, f["b_max"]) for l in ls] + \
           [(f["l_min"], b) for b in bs] + [(f["l_max"], b) for b in bs]
    xy = np.array([S.sky_to_tangent(*S.lb_to_radec(l, b), ra0, dec0) for l, b in edge])
    rows = []
    for sc in cfg["tiles"]["scales"]:
        fov = float(sc["fov_arcsec"])
        step = math.radians(fov * (1.0 - sc["overlap"]) / 3600.0)
        half = math.radians(fov / 2.0 / 3600.0)
        lo, hi = xy.min(0) - half, xy.max(0) + half
        nx = int(math.ceil((hi[0] - lo[0]) / step)) + 1
        ny = int(math.ceil((hi[1] - lo[1]) / step)) + 1
        # centre the grid on the field
        x0 = (lo[0] + hi[0]) / 2.0 - (nx - 1) * step / 2.0
        y0 = (lo[1] + hi[1]) / 2.0 - (ny - 1) * step / 2.0
        pad = fov * 0.75 / 3600.0                       # tile half-diagonal (deg), slightly generous
        n = 0
        for j in range(ny):
            for i in range(nx):
                ra, dec = S.tangent_to_sky(x0 + i * step, y0 + j * step, ra0, dec0)
                l, b = S.radec_to_lb(ra, dec)
                if not S.in_field(cfg, l, b, pad=pad):
                    continue
                tid = f"{sc['name']}_{j:04d}_{i:04d}"
                rows.append(dict(tile=tid, scale_name=sc["name"], fov_arcsec=fov, size=cfg["tiles"]["size"],
                                 ra_c=ra, dec_c=dec, l=l, b=b, file=f"tiles/{sc['name']}/{tid}.jpg"))
                n += 1
        print(f"  {sc['name']:7s} fov {fov:6.0f}\"  ({fov / cfg['tiles']['size']:.3f}\"/px)  overlap {sc['overlap']:.2f}"
              f"  -> {n:6d} tiles, ~{3 * n:6d} hips2fits requests (more where a tile needs recovery)")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="pn_search/config_search.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = S.load_config(args.config, args.set)
    f = cfg["field"]
    print(f"field l = {f['l_min']}..{f['l_max']}, b = {f['b_min']}..{f['b_max']}  "
          f"({S.field_area_deg2(cfg):.2f} deg2), centre RA/Dec = {S.field_centre(cfg)}")
    rows = plan(cfg)
    out = S.run_dir(cfg) / "tiles_plan.csv"
    S.write_csv(out, rows)
    print(f"wrote {out}: {len(rows)} tiles")


if __name__ == "__main__":
    main()
