#!/usr/bin/env python3
"""
How the test field was chosen: known PNe per 5-degree stretch of the IPHAS plane (|b| <= 2.5) against a smooth-disc
expectation, plus how many of the known objects the models trained on.

    python pn_search/choose_field.py --hash hash_true_pne.csv --mimics mimic_catalog_ha.csv \
        [--datasets pn_dataset_ha mimic_dataset_ha --bench-splits splits_bench_v2.json]

expected = known total x (share of an exponential disc, scale length 2.6 kpc, R0 = 8.2 kpc, integrated to 8 kpc along
the line of sight). It ignores extinction, the warp and the survey depth, so it is a rough guide to WHERE PNe are
missing, not a prediction of how many will be found. ratio < 1 = fewer known PNe than the disc suggests.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import search_common as S  # noqa: E402


def disc(l, R0=8.2, h=2.6, smax=8.0, n=400):
    t = 0.0
    for i in range(n):
        s = (i + 0.5) * smax / n
        R = math.sqrt(R0 ** 2 + s ** 2 - 2 * R0 * s * math.cos(math.radians(l)))
        t += math.exp(-(R - R0) / h) * smax / n
    return t


def positions(path):
    out = []
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        try:
            out.append(S.radec_to_lb(float(r["DRAJ2000"]), float(r["DDECJ2000"])))
        except (KeyError, ValueError):
            pass
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hash", default="hash_true_pne.csv")
    ap.add_argument("--mimics", default="mimic_catalog_ha.csv")
    ap.add_argument("--datasets", nargs="*", default=[])
    ap.add_argument("--bench-splits", default="")
    ap.add_argument("--lmin", type=float, default=30)
    ap.add_argument("--lmax", type=float, default=215)
    args = ap.parse_args()
    pn, mi = positions(args.hash), positions(args.mimics)
    dev = []
    if args.bench_splits and Path(args.bench_splits).exists():
        sp = json.load(open(args.bench_splits))
        devset = set(sp.get("dev", []))
        for d in args.datasets:
            for p in Path(d).glob("annotations*.csv"):
                for r in S.read_csv(p):
                    if r["file"] in devset:
                        dev.append(S.radec_to_lb(float(r["ra"]), float(r["dec"])))
    bins = list(range(int(args.lmin), int(args.lmax), 5))
    known = {L: sum(L <= l < L + 5 and abs(b) <= 2.5 for l, b in pn) for L in bins}
    exp = {L: sum(disc(L + d) for d in (0.5, 2.5, 4.5)) / 3 for L in bins}
    k = sum(known.values()) / sum(exp.values())
    print(f"{'l range':>10s} {'known PN':>9s} {'expected':>9s} {'ratio':>6s} {'mimics':>7s}"
          + (f" {'dev frames':>10s}" if dev else ""))
    for L in bins:
        e = exp[L] * k
        line = (f"{L:4d}-{L + 5:<4d} {known[L]:9d} {e:9.1f} {known[L] / e:6.2f} "
                f"{sum(L <= l < L + 5 and abs(b) <= 2.5 for l, b in mi):7d}")
        if dev:
            line += f" {sum(L <= l < L + 5 and abs(b) <= 2.5 for l, b in dev):10d}"
        print(line)


if __name__ == "__main__":
    main()
