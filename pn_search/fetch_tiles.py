#!/usr/bin/env python3
"""
STEP 1b (CPU, SLURM array): fetch every planned tile as an (H-alpha, r, i) composite with the SAME fetch code and
defect checks as the training set, then merge the logs into a manifest with the field coverage.

    python pn_search/fetch_tiles.py --config pn_search/config_search.yaml --shard 0 --num-shards 8
    python pn_search/fetch_tiles.py --config pn_search/config_search.yaml --merge

Fetch (per tile, via halpha_fix/build_pn_dataset_halpha.fetch_halpha_recovering, unchanged):
  * hips2fits JPEG of IPHAS DR2 (or VPHAS+ DR4 where IPHAS does not cover), 512 px, north up, same contrast cut;
  * every frame judged with halpha_defects.find_defects after the JPEG round trip, same thresholds as training
    (no-data, fill, clipped patch, background seam);
  * a defective tile tries the other survey, then is SHIFTED off the defect, by at most tiles.max_shift_frac of its
    width so that the overlap still covers the field. A tile that stays defective is dropped (the models never saw a
    defective frame in training) and its area is reported as lost in the coverage summary.
Saved as JPEG quality 95, as the training frames. Reruns skip tiles already saved; --retry-failed retries the failures
(for example after a CDS outage).

--merge writes search_runs/<run>/tiles_manifest.csv (every tile with status ok / failed and its final centre) and
coverage.txt: for each scale, the fraction of the field covered by at least one clean tile.
"""
import argparse
import csv
import random
import sys
import time
from argparse import Namespace
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import search_common as S  # noqa: E402

LOG_FIELDS = ["tile", "status", "survey", "ra_c", "dec_c", "shift_arcsec", "frames", "shifts", "defects_seen",
              "reason", "time"]


def fetch_opts(cfg):
    t = cfg["tiles"]
    import halpha_defects as hd
    return Namespace(max_shifts=t.get("max_shifts", 2), delay=t.get("delay", 0.3),
                     max_blank_frac=t.get("max_blank_frac", hd.DEFAULT_MAX_BAD_FRAC),
                     max_seams=t.get("max_seams", hd.DEFAULT_MAX_SEAMS), fetch_format=t.get("fetch_format", "jpg"),
                     max_shift_px=int(t.get("max_shift_frac", 0.25) * t["size"]), moc_dir=t.get("moc_dir", ""))


def read_logs(rdir):
    last = {}
    for p in sorted(rdir.glob("fetch_log_shard*.csv")):
        for r in S.read_csv(p):
            last[r["tile"]] = r                            # later rows win (retries)
    return last


def do_fetch(cfg, args):
    import build_pn_dataset_halpha as BP                   # halpha_fix, on PYTHONPATH
    rdir = S.run_dir(cfg)
    plan = S.read_csv(rdir / "tiles_plan.csv")
    mine = plan[args.shard::args.num_shards]
    if args.limit:
        mine = mine[: args.limit]
    opts = fetch_opts(cfg)
    if opts.moc_dir:
        BP.load_mocs(opts.moc_dir)
    prev = read_logs(rdir)
    log_path = rdir / f"fetch_log_shard{args.shard}.csv"
    new = not log_path.exists()
    logf = open(log_path, "a", newline="")
    w = csv.DictWriter(logf, fieldnames=LOG_FIELDS, lineterminator="\n")
    if new:
        w.writeheader()
    stats = Counter()
    t0 = time.time()
    for n, t in enumerate(mine, 1):
        out = rdir / t["file"]
        if out.exists():
            stats["already done"] += 1
            continue
        p = prev.get(t["tile"])
        if p and p["status"] == "failed" and not args.retry_failed:
            stats["failed earlier (use --retry-failed)"] += 1
            continue
        fov, size = float(t["fov_arcsec"]), int(t["size"])
        ra, dec = float(t["ra_c"]), float(t["dec_c"])
        rng = random.Random(f"{cfg['run_name']}-{t['tile']}")
        row = dict(tile=t["tile"], time=time.strftime("%Y-%m-%d %H:%M:%S"))
        try:
            img, ra_c, dec_c, info = BP.fetch_halpha_recovering(
                ra, dec, fov, size, opts, rng, target=None, budget={"frames": cfg["tiles"].get("max_frames_per_tile", 6)})
            out.parent.mkdir(parents=True, exist_ok=True)
            img.save(out, quality=95)                      # same as the training builders
            shift = float(S.sep_arcsec(ra, dec, ra_c, dec_c))
            row.update(status="ok", survey=info["survey"], ra_c=ra_c, dec_c=dec_c, shift_arcsec=shift,
                       frames=info["frames"], shifts=info["shifts"], defects_seen=" ".join(info["seen"]), reason="")
            stats["ok" if not info["shifts"] and not info["seen"] else "ok after recovery"] += 1
        except BP.NoImage as e:
            info = getattr(e, "info", {})
            row.update(status="failed", survey="", ra_c=ra, dec_c=dec, shift_arcsec="", frames=info.get("frames", 0),
                       shifts=info.get("shifts", 0), defects_seen=" ".join(info.get("seen", [])), reason=str(e)[:120])
            stats["failed: " + str(e)[:50]] += 1
        w.writerow({k: S._fmt(v) for k, v in row.items()})
        logf.flush()
        if n % 200 == 0:
            el = time.time() - t0
            print(f"  {n}/{len(mine)} tiles, {el / 60:.1f} min, {dict(stats)}", flush=True)
        time.sleep(opts.delay)
    logf.close()
    print(f"shard {args.shard}/{args.num_shards}: {len(mine)} tiles")
    for k, v in stats.most_common():
        print(f"    {k:<60s} {v}")


def coverage(cfg, tiles, n=150):
    """Fraction of the field covered by >= 1 clean tile, per scale (grid of n x n points in l, b)."""
    f = cfg["field"]
    ls = np.linspace(f["l_min"], f["l_max"], n)
    bs = np.linspace(f["b_min"], f["b_max"], n)
    pts = [S.lb_to_radec(l, b) for b in bs for l in ls]
    res = {}
    for sc in cfg["tiles"]["scales"]:
        tl = [t for t in tiles if t["scale_name"] == sc["name"]]
        if not tl:
            res[sc["name"]] = 0.0
            continue
        idx = S.TileIndex(tl)
        res[sc["name"]] = float(np.mean([bool(idx.containing(ra, dec)) for ra, dec in pts]))
    return res


def do_merge(cfg):
    rdir = S.run_dir(cfg)
    plan = S.read_csv(rdir / "tiles_plan.csv")
    logs = read_logs(rdir)
    rows, st = [], Counter()
    for t in plan:
        r = dict(t)
        lg = logs.get(t["tile"])
        if lg is None or (lg["status"] == "ok" and not (rdir / t["file"]).exists()):
            r.update(status="missing", survey="", reason="not fetched yet")
        else:
            r.update(status=lg["status"], survey=lg["survey"], reason=lg["reason"], shift_arcsec=lg["shift_arcsec"],
                     defects_seen=lg["defects_seen"])
            if lg["status"] == "ok":
                r.update(ra_c=lg["ra_c"], dec_c=lg["dec_c"])
                l, b = S.radec_to_lb(float(lg["ra_c"]), float(lg["dec_c"]))
                r.update(l=l, b=b)
        rows.append(r)
        st[(t["scale_name"], r["status"])] += 1
    S.write_csv(rdir / "tiles_manifest.csv", rows)
    ok = S.load_manifest(rdir / "tiles_manifest.csv")
    cov = coverage(cfg, ok)
    lines = [f"field {cfg['field']}  area {S.field_area_deg2(cfg):.2f} deg2", ""]
    for sc in cfg["tiles"]["scales"]:
        nm = sc["name"]
        tot = sum(v for (s, _), v in st.items() if s == nm)
        lines.append(f"{nm:7s} tiles {tot:6d}: ok {st[(nm, 'ok')]:6d}  failed {st[(nm, 'failed')]:5d}  "
                     f"missing {st[(nm, 'missing')]:5d}   field covered by clean tiles: {100 * cov[nm]:.1f}%")
    surveys = Counter(r["survey"] for r in rows if r["status"] == "ok")
    reasons = Counter(r["reason"][:60] for r in rows if r["status"] == "failed")
    lines += ["", f"surveys of clean tiles: {dict(surveys)}", "failure reasons:"]
    lines += [f"    {v:6d}  {k}" for k, v in reasons.most_common(10)]
    if any(st[(sc['name'], 'missing')] for sc in cfg["tiles"]["scales"]):
        lines.append("\nSOME TILES ARE MISSING: a fetch shard did not finish. Resubmit the fetch array (done tiles are skipped).")
    txt = "\n".join(lines)
    (rdir / "coverage.txt").write_text(txt + "\n")
    print(txt)
    print(f"\nwrote {rdir / 'tiles_manifest.csv'} and {rdir / 'coverage.txt'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="pn_search/config_search.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="only the first N tiles of this shard (smoke test)")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--merge", action="store_true", help="merge the shard logs into tiles_manifest.csv + coverage")
    args = ap.parse_args()
    cfg = S.load_config(args.config, args.set)
    if args.merge:
        do_merge(cfg)
    else:
        do_fetch(cfg, args)


if __name__ == "__main__":
    main()
