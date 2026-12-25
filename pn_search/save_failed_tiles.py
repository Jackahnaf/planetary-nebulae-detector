#!/usr/bin/env python3
"""
Save the tiles that the defect check rejected, so you can look at them by eye. Nothing here goes into the search.

    python pn_search/save_failed_tiles.py --config pn_search/config_search.yaml --tiles fine_0006_0141 fine_0007_0142
    python pn_search/save_failed_tiles.py --config pn_search/config_search.yaml --n 20      # first 20 failures

Each tile is fetched at its planned centre from its first survey with NO defect check, and saved as
search_runs/<run>/debug_failed/<tile>.jpg, with a text file <tile>.txt holding the defect report (categories and
seam count). Open the jpg next to a clean tile, and tell me which tiles are real survey seams or streaks.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import search_common as S  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="pn_search/config_search.yaml")
    ap.add_argument("--tiles", nargs="*", default=[])
    ap.add_argument("--n", type=int, default=0)
    args = ap.parse_args()
    cfg = S.load_config(args.config, [])
    import build_pn_dataset_halpha as BP
    import halpha_defects as hd
    from fetch_tiles import fetch_opts, read_logs
    rdir = S.run_dir(cfg)
    out = rdir / "debug_failed"
    out.mkdir(exist_ok=True)
    plan = {t["tile"]: t for t in S.read_csv(rdir / "tiles_plan.csv")}
    logs = read_logs(rdir)
    names = args.tiles or [k for k, v in logs.items() if v["status"] == "failed"][: args.n]
    opts = fetch_opts(cfg)
    for name in names:
        t = plan.get(name)
        if t is None:
            print(f"{name}: not in the plan")
            continue
        key = "iphas" if S.in_field(cfg, float(t["l"]), float(t["b"])) else "vphas"
        try:
            hips = BP.HALPHA_BANDS[key]
            bands = [BP._hips_band(h, float(t["ra_c"]), float(t["dec_c"]), float(t["fov_arcsec"]),
                                   int(t["size"]), 60, opts.fetch_format)[0] for h in hips]
        except Exception as e:                      # noqa: BLE001 - reported per tile
            print(f"{name}: fetch failed ({str(e)[:100]})")
            continue
        img = Image.merge("RGB", tuple(Image.fromarray(np.asarray(b)) for b in bands))
        img.save(out / f"{name}.jpg", quality=95)
        rep = hd.find_defects([np.asarray(b) for b in bands])
        (out / f"{name}.txt").write_text(f"{hd.describe(rep)}\nseams: {rep['n_seams']}\n")
        print(f"{name}: saved ({hd.describe(rep)})")
    print(f"open {out}")


if __name__ == "__main__":
    main()
