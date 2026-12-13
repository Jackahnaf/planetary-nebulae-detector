#!/usr/bin/env python3
"""
Problem 2, step C: how much of the score is brightness?  numpy only.

    python robustness_p23/brightness_report.py --pred robustness_p23/predictions_existing.csv --out robustness_p23/brightness

For each model it reports
  * the share of PNe and of mimics in each S/N quartile (the quartiles are those of the PNe), so the 72 %-of-mimics-in-
    the-faintest-quartile figure of the paper is re-derived from the same table;
  * the AUC INSIDE each S/N quartile (PNe vs mimics of similar brightness, no matching needed), with 95 % bootstrap
    intervals that resample whole objects, and the number of each class. Bins with fewer than --min-per-class of either
    class are shown as n/a;
  * the AUC of S/N alone (a classifier that just says 'brighter = PN'), for scale.
If the in-quartile AUCs stay close to the overall AUC, brightness is not what the network is using.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from match_and_score import auc_np, fnum, group_bootstrap, slog


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", default="brightness")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--min-per-class", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    by = defaultdict(list)
    with open(args.pred, newline="") as f:
        for r in csv.DictReader(f):
            by[(r["variant"], r["arch"])].append(r)
    lines, table = ["BRIGHTNESS CHECK", ""], []
    for (v, a), rs in sorted(by.items()):
        p = np.array([fnum(r["p_all"]) for r in rs])
        y = np.array([int(float(r["y"])) for r in rs])
        s = slog([fnum(r["snr"]) for r in rs])
        g = np.array([r["group"] for r in rs])
        ok = np.isfinite(p) & np.isfinite(s)
        p, y, s, g = p[ok], y[ok], s[ok], g[ok]
        if (y == 1).sum() < args.min_per_class or (y == 0).sum() < args.min_per_class:
            continue
        edges = np.quantile(s[y == 1], [0.25, 0.5, 0.75])
        q = np.searchsorted(edges, s)                      # 0 = faintest PN quartile ... 3 = brightest (open-ended)
        tot = auc_np(y, p)
        lines.append(f"{v}/{a}: overall AUC {tot:.3f}   S/N-only AUC {auc_np(y, s):.3f}   "
                     f"({int((y == 1).sum())} PN, {int((y == 0).sum())} mimic)")
        lines.append(f"   {'S/N quartile (of PNe)':24s}{'PN':>5s}{'mimic':>7s}{'% of all PN':>13s}{'% of all mimics':>17s}   AUC inside quartile [95% CI]")
        for k, name in enumerate(["Q1 faintest", "Q2", "Q3", "Q4 brightest"]):
            m = q == k
            npn, nmi = int((m & (y == 1)).sum()), int((m & (y == 0)).sum())
            if npn >= args.min_per_class and nmi >= args.min_per_class:
                au = auc_np(y[m], p[m])
                lo, hi = group_bootstrap(auc_np, y[m], p[m], g[m], n=args.boot, seed=args.seed)
                txt = f"{au:.3f} [{lo:.3f}, {hi:.3f}]"
            else:
                au, lo, hi, txt = float("nan"), float("nan"), float("nan"), "n/a (too few of one class)"
            lines.append(f"   {name:24s}{npn:5d}{nmi:7d}{100 * npn / (y == 1).sum():13.0f}{100 * nmi / (y == 0).sum():17.0f}   {txt}")
            table.append(dict(variant=v, arch=a, quartile=name, n_pn=npn, n_mimic=nmi, auc=au, auc_lo=lo, auc_hi=hi,
                              overall_auc=tot))
        lines.append("")
    lines += ["How to read this: if the AUC inside the faintest quartile (where most mimics sit) is close to the overall AUC,",
              "the network separates PNe from mimics of similar brightness. A clear drop there means brightness was doing part of the work."]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()) if table else ["variant"])
        w.writeheader()
        for r in table:
            w.writerow({k: (f"{x:.4f}" if isinstance(x, float) else x) for k, x in r.items()})
    open(args.out + ".txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
