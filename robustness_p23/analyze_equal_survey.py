#!/usr/bin/env python3
"""
Problem 3, analysis: equal-size cross-survey transfer.  numpy only.

    python robustness_p23/analyze_equal_survey.py --runs-dir runs_bench --experiment bench_v2_eq --out robustness_p23/eq_survey

Every run trained on the SAME number of PNe and mimics from one survey, and was validated on that survey's held-out
part ('within') and on the whole other survey ('cross'). So for each model and training survey you get:
    within AUC, cross AUC and their gap, per random draw; then mean and SD over the draws.
The direction asymmetry is  cross(VPHAS+ -> IPHAS) - cross(IPHAS -> VPHAS+)  at equal training size, per draw.
If the asymmetry shrinks to about 0 here, the old IPHAS->VPHAS+ drop was mostly a training-size effect.
SDs are over draws that share images, so they describe the spread of the result, not a formal confidence interval.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from match_and_score import auc_np, fnum


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default="runs_bench")
    ap.add_argument("--experiment", default="bench_v2_eq")
    ap.add_argument("--variant", default="main")
    ap.add_argument("--min-class", type=int, default=10, help="skip an evaluation part with fewer PNe or mimics than this")
    ap.add_argument("--out", default="eq_survey")
    args = ap.parse_args()
    root = Path(args.runs_dir) / args.experiment
    res = defaultdict(dict)                                     # (arch, train_survey) -> {draw: (within, cross, n_pn, n_mim)}
    notes = []
    for d in sorted(root.glob(f"{args.variant}__*/eq_train_*/fold*/predictions.csv")):
        arch = d.parents[2].name.split("__", 1)[1]
        ts = d.parents[1].name.replace("eq_train_", "")
        fold = int(d.parents[0].name.replace("fold", ""))
        rows = list(csv.DictReader(open(d, newline="")))
        y = np.array([int(float(r["y"])) for r in rows])
        p = np.array([fnum(r["p_pn"]) for r in rows])
        within = np.array([r["survey"].startswith(ts[:4]) for r in rows])
        out = []
        for sel in (within, ~within):
            n1, n0 = int((y[sel] == 1).sum()), int((y[sel] == 0).sum())
            out.append(auc_np(y[sel], p[sel]) if min(n1, n0) >= args.min_class else float("nan"))
            out.append((n1, n0))
        res[(arch, ts)][fold] = (out[0], out[2], out[1], out[3])
    if not res:
        raise SystemExit(f"no eq_train_* predictions under {root}")
    nm = {"iphas": "IPHAS", "vphas": "VPHAS+"}
    lines = ["EQUAL-SIZE CROSS-SURVEY TRANSFER", "",
             f"{'model':14s}{'trained on':12s}{'draws':>6s}{'within AUC':>16s}{'cross AUC':>16s}{'gap (within-cross)':>20s}"]
    rows_out = []
    for (arch, ts), by in sorted(res.items()):
        w = np.array([v[0] for v in by.values()])
        c = np.array([v[1] for v in by.values()])
        f = lambda x: f"{np.nanmean(x):.3f} +/- {np.nanstd(x, ddof=1) if np.isfinite(x).sum() > 1 else float('nan'):.3f}"
        lines.append(f"{arch:14s}{nm[ts]:12s}{len(by):6d}{f(w):>16s}{f(c):>16s}{f(w - c):>20s}")
        rows_out.append(dict(arch=arch, trained_on=nm[ts], draws=len(by), within_mean=np.nanmean(w), cross_mean=np.nanmean(c),
                             gap_mean=np.nanmean(w - c)))
    lines += ["", "Direction asymmetry at equal training size (cross AUC of VPHAS+->IPHAS minus IPHAS->VPHAS+, by draw):"]
    for arch in sorted({a for a, _ in res}):
        a, b = res.get((arch, "vphas"), {}), res.get((arch, "iphas"), {})
        ds = sorted(set(a) & set(b))
        if not ds:
            continue
        diff = np.array([a[k][1] - b[k][1] for k in ds])
        lines.append(f"  {arch:14s} mean {np.nanmean(diff):+.3f}  (draws {len(ds)}, positive in {int((diff > 0).sum())} of {len(ds)})")
    lines += ["", "Compare with the paper's unequal-size result (VPHAS+->IPHAS about 0.97, IPHAS->VPHAS+ 0.88-0.93).",
              "A within AUC clearly above the cross AUC means a real survey shift remains after equalising training size."]
    open(args.out + ".txt", "w").write("\n".join(lines) + "\n")
    with open(args.out + ".csv", "w", newline="") as fh:
        w_ = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
        w_.writeheader()
        for r in rows_out:
            w_.writerow({k: (f"{x:.4f}" if isinstance(x, float) else x) for k, x in r.items()})
    print("\n".join(lines))


if __name__ == "__main__":
    main()
