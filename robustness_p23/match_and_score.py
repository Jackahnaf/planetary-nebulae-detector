#!/usr/bin/env python3
"""
Step 4 of the compact-object evaluation: score the predictions on the compact set, with and without matching the PNe
and mimics on brightness (and size). Needs numpy only (matplotlib optional, for the figure). Runs anywhere.

    python match_and_score.py --pred compact_eval/predictions_compact.csv --out compact_eval/results

For every (variant, architecture) in the prediction file it reports, with 95 % bootstrap intervals that resample
whole OBJECTS (both frames of an object move together, as in the main paper):

  all              every compact PN and mimic with a score
  snr_matched      each object of the smaller class is paired with the nearest unused object of the other class
                   in H-alpha S/N (signed log), inside a caliper; unmatched objects are dropped
  snr_size_matched the same, matching on S/N and on the object's size in arcsec together
  type:<mimic>     S/N-matched AUC of the PNe against ONE mimic type (matching redone inside each type)
  snr_only         AUC of the S/N value itself used as the classifier, on the same matched set: it should be near
                   0.5 after matching (that is the check that the matching worked)

Score used: p_unseen (average over the CV fold models that never saw that object's 5-degree sky block) when
available, otherwise p_all (flagged in the output). See README_compact.md.
"""
import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


# ------------------------------------------------------------------------------------------------ metrics
def auc_np(y, p):
    y, p = np.asarray(y), np.asarray(p, float)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    _, inv = np.unique(p, return_inverse=True)
    cnt = np.bincount(inv)
    cum = np.cumsum(cnt) - cnt / 2.0 + 0.5                      # average rank of each distinct value
    ranks = cum[inv]
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def recall_at_fpr(y, p, fpr=0.05):
    y, p = np.asarray(y), np.asarray(p, float)
    neg = p[y == 0]
    if len(neg) == 0 or (y == 1).sum() == 0:
        return float("nan")
    thr = np.quantile(neg, 1 - fpr)
    return float((p[y == 1] > thr).mean())


def group_bootstrap(fn, y, p, groups, n=1000, seed=0):
    y, p, groups = np.asarray(y), np.asarray(p, float), np.asarray(groups)
    ug, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == i)[0] for i in range(len(ug))]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(ug), len(ug))
        idx = np.concatenate([members[i] for i in pick])
        v = fn(y[idx], p[idx])
        if v == v:
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def slog(x):
    x = np.asarray(x, float)
    return np.sign(x) * np.log10(1.0 + np.abs(x))


# ------------------------------------------------------------------------------------------------ matching
def match_1to1(X_pn, X_mim, caliper):
    """Greedy nearest-neighbour matching without replacement. X_* are (n, d) feature arrays.
    The smaller class is matched into the larger one; the tightest pairs are made first.
    Returns (pn_index, mimic_index) arrays of equal length."""
    swap = len(X_pn) > len(X_mim)
    A, B = (X_mim, X_pn) if swap else (X_pn, X_mim)
    if len(A) == 0 or len(B) == 0:
        return np.array([], int), np.array([], int)
    D = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
    order = np.argsort(D.min(axis=1))
    used = np.zeros(len(B), bool)
    ia, ib = [], []
    for i in order:
        d = np.where(used, np.inf, D[i])
        j = int(np.argmin(d))
        if d[j] <= caliper:
            used[j] = True
            ia.append(i)
            ib.append(j)
    ia, ib = np.array(ia, int), np.array(ib, int)
    return (ib, ia) if swap else (ia, ib)


def smd(a, b):
    """Standardised mean difference of one covariate between two groups."""
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    s = math.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2.0)
    return float((np.mean(a) - np.mean(b)) / s) if s > 0 else 0.0


# ------------------------------------------------------------------------------------------------ main
def read_predictions(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def fnum(x):
    try:
        v = float(x)
        return v if v == v else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def evaluate_set(y, p, g, snr, label, extra, n_boot, seed):
    row = dict(extra)
    row.update(subset=label, n_pn=int((y == 1).sum()), n_mimic=int((y == 0).sum()))
    row["auc"] = auc_np(y, p)
    row["auc_lo"], row["auc_hi"] = group_bootstrap(auc_np, y, p, g, n=n_boot, seed=seed)
    row["recall_at_5pct_fpr"] = recall_at_fpr(y, p, 0.05)
    row["snr_only_auc"] = auc_np(y, slog(snr))
    row["snr_only_lo"], row["snr_only_hi"] = group_bootstrap(auc_np, y, slog(snr), g, n=n_boot, seed=seed)
    row["smd_snr_pn_minus_mimic"] = smd(slog(snr)[y == 1], slog(snr)[y == 0])
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", default="compact_results", help="output prefix (writes <out>.csv, <out>.txt, <out>.pdf)")
    ap.add_argument("--score", default="unseen", choices=["unseen", "all"],
                    help="unseen = only objects whose sky block no model fold trained on (default, no leakage)")
    ap.add_argument("--caliper-snr", type=float, default=0.10, help="max difference in signed log10 S/N")
    ap.add_argument("--caliper-2d", type=float, default=0.15, help="max distance in (signed log S/N, log10 size)")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--min-per-class", type=int, default=20, help="skip subsets smaller than this")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = read_predictions(args.pred)
    if not rows:
        sys.exit("empty prediction file")
    by_model = defaultdict(list)
    for r in rows:
        by_model[(r["variant"], r["arch"])].append(r)

    results, notes = [], []
    for (variant, arch), rs in sorted(by_model.items()):
        col = "p_unseen" if args.score == "unseen" else "p_all"
        p = np.array([fnum(r[col]) for r in rs])
        y = np.array([int(float(r["y"])) for r in rs])
        snr = np.array([fnum(r["snr"]) for r in rs])
        size = np.array([fnum(r["obj_arcsec"]) for r in rs])
        g = np.array([r["group"] for r in rs])
        sub = np.array([r.get("subtype", "") for r in rs])
        ok = np.isfinite(p) & np.isfinite(snr) & np.isfinite(size) & (size > 0)
        notes.append(f"{variant}/{arch}: {len(rs)} rows, {int(ok.sum())} scored with {col} and a finite S/N "
                     f"({int((ok & (y == 1)).sum())} PN, {int((ok & (y == 0)).sum())} mimic)")
        y, p, snr, size, g, sub = y[ok], p[ok], snr[ok], size[ok], g[ok], sub[ok]
        extra = dict(variant=variant, arch=arch, score=col)
        if (y == 1).sum() < args.min_per_class or (y == 0).sum() < args.min_per_class:
            notes.append("  too few objects, skipped")
            continue

        results.append(evaluate_set(y, p, g, snr, "all", extra, args.boot, args.seed))

        s = slog(snr)
        feat1 = s[:, None]
        feat2 = np.column_stack([s, np.log10(size)])
        for label, feat, cal in (("snr_matched", feat1, args.caliper_snr),
                                 ("snr_size_matched", feat2, args.caliper_2d)):
            ip, im = match_1to1(feat[y == 1], feat[y == 0], cal)
            pn_idx, mi_idx = np.where(y == 1)[0][ip], np.where(y == 0)[0][im]
            idx = np.concatenate([pn_idx, mi_idx])
            if len(pn_idx) < args.min_per_class:
                notes.append(f"  {label}: only {len(pn_idx)} pairs inside the caliper, skipped")
                continue
            results.append(evaluate_set(y[idx], p[idx], g[idx], snr[idx], label, extra, args.boot, args.seed))
            if label == "snr_matched":
                matched_idx = idx

        # per mimic type, matched on S/N inside the type
        for t in sorted(set(sub[y == 0])):
            sel = (y == 1) | (sub == t)
            yy, ss = y[sel], s[sel]
            ip, im = match_1to1(ss[yy == 1][:, None], ss[yy == 0][:, None], args.caliper_snr)
            if len(ip) < args.min_per_class:
                continue
            ids = np.where(sel)[0]
            idx = np.concatenate([ids[yy == 1][ip], ids[yy == 0][im]])
            results.append(evaluate_set(y[idx], p[idx], g[idx], snr[idx], f"type:{t}", extra, args.boot, args.seed))

    if not results:
        sys.exit("no subsets large enough to score; " + "; ".join(notes))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["variant", "arch", "score", "subset", "n_pn", "n_mimic", "auc", "auc_lo", "auc_hi",
              "recall_at_5pct_fpr", "snr_only_auc", "snr_only_lo", "snr_only_hi", "smd_snr_pn_minus_mimic"]
    with open(str(out) + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerow({k: (f"{r[k]:.4f}" if isinstance(r[k], float) else r[k]) for k in fields})

    lines = ["COMPACT-OBJECT EVALUATION", "", *notes, ""]
    lines.append(f"{'model':28s} {'subset':18s} {'nPN':>5s} {'nMim':>5s}  {'AUC [95% CI]':24s} {'S/N-only AUC':>12s} "
                 f"{'SMD(S/N)':>9s}")
    for r in results:
        lines.append(f"{r['variant'] + '/' + r['arch']:28s} {r['subset']:18s} {r['n_pn']:5d} {r['n_mimic']:5d}  "
                     f"{r['auc']:.3f} [{r['auc_lo']:.3f}, {r['auc_hi']:.3f}]    {r['snr_only_auc']:12.3f} "
                     f"{r['smd_snr_pn_minus_mimic']:9.2f}")
    lines += ["", "How to read this:",
              "  * S/N-only AUC on a matched set should be close to 0.5 and SMD(S/N) close to 0 (|SMD| < 0.1 is good);",
              "    if not, the matching did not remove the brightness difference and the matched AUC means little.",
              "  * Compare AUC 'all' with 'snr_matched': a small drop means brightness is not what separates the classes;",
              "    a large drop means part of the headline AUC came from PNe simply being brighter.",
              "  * Intervals resample whole objects. Few compact objects means wide intervals: do not over-read small gaps."]
    open(str(out) + ".txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        subsets = ["all", "snr_matched", "snr_size_matched"]
        models = sorted({(r["variant"], r["arch"]) for r in results})
        fig, ax = plt.subplots(figsize=(6.8, 0.5 * len(models) * 1.6 + 1.2))
        ypos = np.arange(len(models))[::-1]
        col = {"all": "#7f7f7f", "snr_matched": "#0072B2", "snr_size_matched": "#D55E00"}
        for k, sname in enumerate(subsets):
            for yi, m in zip(ypos, models):
                r = next((x for x in results if (x["variant"], x["arch"]) == m and x["subset"] == sname), None)
                if r:
                    ax.errorbar(r["auc"], yi + (1 - k) * 0.2, xerr=[[r["auc"] - r["auc_lo"]], [r["auc_hi"] - r["auc"]]],
                                fmt="o", color=col[sname], ms=4, lw=1, capsize=2, label=sname)
        h, l = ax.get_legend_handles_labels()
        ax.legend(dict(zip(l, h)).values(), dict(zip(l, h)).keys(), frameon=False, fontsize=8, loc="lower left")
        ax.set_yticks(ypos)
        ax.set_yticklabels([f"{v}/{a}" for v, a in models], fontsize=8)
        ax.set_xlabel("ROC AUC, compact PNe vs compact mimics")
        ax.axvline(0.5, color="k", lw=0.5, ls=":")
        ax.grid(axis="x", lw=0.3, alpha=0.5)
        fig.savefig(str(out) + ".pdf", bbox_inches="tight")
        print(f"\nwrote {out}.csv, {out}.txt, {out}.pdf")
    except ImportError:
        print(f"\nwrote {out}.csv, {out}.txt (matplotlib not installed, no figure)")


if __name__ == "__main__":
    main()
