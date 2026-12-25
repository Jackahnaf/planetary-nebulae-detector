#!/usr/bin/env python3
"""
Pool every benchmark run and answer the questions. Writes <runs_dir>/<experiment>/report/ :
report.md (all tables, with 95 % intervals), tables/*.csv, figures/*.png.

    python analyze_bench.py                                  # reference model = best CNN by CV AUC
    python analyze_bench.py --ref main__convnext_tiny --compact-arcsec 5

Sections
  1  Leaderboard on the grouped, stratified CV folds (pooled held-out predictions) incl. the existing detector and
     the metadata / acquisition / size / morphology baselines; paired AUC differences vs the reference.
  2  External test across surveys (train VPHAS+ -> test IPHAS and the reverse) next to the CV score on the same images.
  3  Leakage + shortcut controls: random image-level split vs grouped split; background-only (object masked) and
     object-only (background masked) models; survey / defect decodability of the CNN embeddings.
  4  Defects: QC-clean vs defective held-out images; model trained on clean frames only; synthetic defect injection.
  5  Error analysis of the reference model: hardest mimic types; angular size; faintness (snr); compact PNe vs
     stellar mimics; which H-alpha morphology separates PNe from H II regions; what makes the hard mimics PN-like.
  6  Grad-CAM: share and enrichment of attention per region; deletion check; attention on artifacts.
Interpret every number with its interval: many subgroups are small.
"""
import argparse
import glob
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

import bench_common as B

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


# ---------------------------------------------------------------------------------------------- loading
def load_runs(root):
    """{model: {split: [rows]}}; model = '<variant>__<arch>'."""
    runs = defaultdict(lambda: defaultdict(list))
    for p in sorted(glob.glob(str(root / "*" / "*" / "fold*" / "predictions.csv"))):
        parts = Path(p).parts
        model, split = parts[-4], parts[-3]
        for r in B.read_csv(p):
            for k in list(r):
                if k.startswith("p_") or k in ("y", "snr", "diam", "obj_arcsec", "l", "b", "fov", "box_side_px"):
                    r[k] = float(r[k]) if r[k] not in ("", None) else float("nan")
            r["y"] = int(r["y"])
            runs[model][split].append(r)
    return runs


def arr(rows, k):
    return np.array([r[k] for r in rows], dtype=float)


def metric_row(rows, n_boot):
    y, p = arr(rows, "y").astype(int), arr(rows, "p_pn")
    g = np.array([r["group"] for r in rows])
    a = B.auc(y, p)
    lo, hi = B.group_bootstrap(B.auc, y, p, g, n=n_boot)
    folds = sorted({r["fold"] for r in rows})
    fa = [B.auc(arr([r for r in rows if r["fold"] == f], "y").astype(int),
                arr([r for r in rows if r["fold"] == f], "p_pn")) for f in folds]
    return dict(n=len(rows), folds=len(folds), auc=a, auc_lo=lo, auc_hi=hi, fold_auc_mean=float(np.nanmean(fa)),
                fold_auc_sd=float(np.nanstd(fa)) if len(fa) > 1 else float("nan"),
                bal_acc=B.balanced_acc(y, p), pn_recall_at_5pct_fpr=B.recall_at_fpr(y, p, 0.05))


def paired_auc_diff(a_rows, b_rows, n_boot):
    """AUC(a) - AUC(b) on the images both scored, group bootstrap."""
    bm = {r["file"]: r for r in b_rows}
    common = [r for r in a_rows if r["file"] in bm]
    if len(common) < 10:
        return float("nan"), float("nan"), float("nan")
    y = arr(common, "y").astype(int)
    pa = arr(common, "p_pn")
    pb = np.array([bm[r["file"]]["p_pn"] for r in common])
    g = np.array([r["group"] for r in common])
    d = B.auc(y, pa) - B.auc(y, pb)
    lo, hi = _boot2(y, pa, pb, g, n_boot)
    return d, lo, hi


def _boot2(y, pa, pb, g, n):
    if len(y) == 0:
        return float("nan"), float("nan")
    ug, inv = np.unique(g, return_inverse=True)
    mem = [np.where(inv == i)[0] for i in range(len(ug))]
    rng = np.random.default_rng(1)
    v = []
    for _ in range(n):
        idx = np.concatenate([mem[i] for i in rng.integers(0, len(ug), len(ug))])
        d = B.auc(y[idx], pa[idx]) - B.auc(y[idx], pb[idx])
        if d == d:
            v.append(d)
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if v else (float("nan"),) * 2


def fmt(x, nd=3):
    return "-" if x is None or (isinstance(x, float) and x != x) else f"{x:.{nd}f}"


def ci(a, lo, hi, nd=3):
    return f"{fmt(a, nd)} [{fmt(lo, nd)}, {fmt(hi, nd)}]"


def md_table(rows, cols, head=None):
    head = head or cols
    s = "| " + " | ".join(head) + " |\n|" + "---|" * len(cols) + "\n"
    for r in rows:
        s += "| " + " | ".join(str(r.get(c, "")) for c in cols) + " |\n"
    return s


# ---------------------------------------------------------------------------------------------- plotting
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                         "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    return plt


def fig_roc(models, path):
    from sklearn.metrics import roc_curve
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for i, (name, rows) in enumerate(models[:8]):
        y, p = arr(rows, "y").astype(int), arr(rows, "p_pn")
        f, t, _ = roc_curve(y, p)
        ax.plot(f, t, lw=2, color=PALETTE[i], label=f"{name} (AUC {B.auc(y, p):.3f})")
    ax.plot([0, 1], [0, 1], lw=1, color=TEXT2, ls=":")
    ax.set_xlabel("mimics called PN (false positive rate)")
    ax.set_ylabel("PNe recovered (true positive rate)")
    ax.set_title("PN vs mimic, grouped CV (pooled held-out folds)", fontsize=9, color=TEXT)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_bins(tab, xkey, series, path, xlabel, ylabel, title):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5, 3.4))
    x = np.arange(len(tab))
    for i, (key, lo, hi, lab) in enumerate(series):
        v = np.array([t[key] for t in tab], float)
        ax.plot(x, v, lw=2, marker="o", ms=5, color=PALETTE[i], label=lab)
        ax.fill_between(x, [t[lo] for t in tab], [t[hi] for t in tab], color=PALETTE[i], alpha=0.15, lw=0)
    ax.set_xticks(x)
    ax.set_xticklabels([t[xkey] for t in tab], fontsize=7)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=9, color=TEXT)
    if len(series) > 1:
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_hbar(labels, vals, los, his, path, xlabel, title):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5, 0.35 * len(labels) + 1.2))
    y = np.arange(len(labels))
    ax.barh(y, vals, height=0.6, color=PALETTE[0])
    ax.errorbar(vals, y, xerr=[np.array(vals) - np.array(los), np.array(his) - np.array(vals)], fmt="none",
                ecolor=TEXT2, lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=9, color=TEXT)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_cam(regions, groups, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 3.2))
    w = 0.8 / len(groups)
    x = np.arange(len(regions))
    for i, (lab, vals) in enumerate(groups):
        ax.bar(x + (i - (len(groups) - 1) / 2) * w, vals, width=w * 0.92, color=PALETTE[i], label=lab)
    ax.axhline(1, color=TEXT2, lw=1, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(regions)
    ax.set_ylabel("attention enrichment (CAM share / area share)")
    ax.set_title("Where the model looks (1 = no preference)", fontsize=9, color=TEXT)
    ax.legend(fontsize=7)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- analyses
def rate_ci(k, n):
    lo, hi = B.wilson(k, n)
    lo, hi = max(0.0, lo), min(1.0, hi)
    return (k / n if n else float("nan")), lo, hi


def size_bins(x, edges):
    labs = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        labs.append(f"{lo:g}-{hi:g}\"" if hi != np.inf else f">{lo:g}\"")
    idx = np.digitize(x, edges[1:-1])
    return idx, labs


def error_analysis(rows, feats, args, rep, tabdir, figdir, sub_rows=None):
    thr = args.threshold
    y = arr(rows, "y").astype(int)
    p = arr(rows, "p_pn")
    g = np.array([r["group"] for r in rows])
    pn = y == 1
    out = []

    # --- hardest mimic types
    t = []
    for s in sorted({r["subtype"] for r in rows if r["kind"] == "mimic"}):
        m = np.array([r["subtype"] == s for r in rows])
        k = int((p[m] >= thr).sum())
        fr, lo, hi = rate_ci(k, int(m.sum()))
        sel = m | pn
        a = B.auc(y[sel], p[sel])
        alo, ahi = B.group_bootstrap(B.auc, y[sel], p[sel], g[sel], n=args.boot)
        t.append(dict(subtype=s, n=int(m.sum()), called_pn=k, fp_rate=fr, fp_lo=lo, fp_hi=hi,
                      mean_p_pn=float(p[m].mean()), auc_vs_pn=a, auc_lo=alo, auc_hi=ahi))
    t.sort(key=lambda d: -d["fp_rate"])
    B.write_csv(tabdir / "mimic_types.csv", t)
    out.append("### 5a  Which mimics are hardest?\n\nFalse-positive rate = share of that mimic type called PN at "
               f"P(PN) >= {thr}; AUC = PNe vs that type only (1 = perfectly separated).\n\n")
    out.append(md_table([dict(subtype=d["subtype"], n=d["n"], fp=ci(d["fp_rate"], d["fp_lo"], d["fp_hi"], 2),
                              mp=fmt(d["mean_p_pn"], 2), auc=ci(d["auc_vs_pn"], d["auc_lo"], d["auc_hi"]))
                         for d in t], ["subtype", "n", "fp", "mp", "auc"],
                        ["mimic type", "images", "called PN [95% CI]", "mean P(PN)", "AUC vs PNe [95% CI]"]))
    if t:
        fig_hbar([d["subtype"] for d in t], [d["fp_rate"] for d in t], [d["fp_lo"] for d in t],
                 [d["fp_hi"] for d in t], figdir / "mimic_fp_rate.png", f"share called PN (P >= {thr})",
                 "Hardest mimic types (reference model)")

    # --- angular size
    edges = [0, args.compact_arcsec, 10, 20, 60, np.inf]
    diam = arr(rows, "diam")
    cat = np.array([(r["kind"] == "pn") or (r.get("diam_source") == "catalog") for r in rows])
    idx, labs = size_bins(np.nan_to_num(diam, nan=-1), edges)
    st = []
    for i, lab in enumerate(labs):
        mp = pn & (idx == i) & (diam == diam)
        mm = (~pn) & (idx == i) & cat & (diam == diam)
        rec, rlo, rhi = rate_ci(int((p[mp] >= thr).sum()), int(mp.sum()))
        fpr, flo, fhi = rate_ci(int((p[mm] >= thr).sum()), int(mm.sum()))
        sel = mp | mm
        a = B.auc(y[sel], p[sel])
        alo, ahi = B.group_bootstrap(B.auc, y[sel], p[sel], g[sel], n=args.boot // 2)
        st.append(dict(size=lab, n_pn=int(mp.sum()), n_mimic=int(mm.sum()), pn_recall=rec, rec_lo=rlo, rec_hi=rhi,
                       mimic_fp=fpr, fp_lo=flo, fp_hi=fhi, auc=a, auc_lo=alo, auc_hi=ahi))
    B.write_csv(tabdir / "by_size.csv", st)
    out.append("\n### 5b  Does angular size matter?\n\nCatalogue major diameter. Mimics only where the catalogue "
               "gives a real size (diam_source = catalog; sampled sizes are not physical). AUC = PNe vs mimics of "
               "the same size bin.\n\n")
    out.append(md_table([dict(s=d["size"], a=d["n_pn"], b=d["n_mimic"], r=ci(d["pn_recall"], d["rec_lo"], d["rec_hi"], 2),
                              f=ci(d["mimic_fp"], d["fp_lo"], d["fp_hi"], 2), u=ci(d["auc"], d["auc_lo"], d["auc_hi"]))
                         for d in st], ["s", "a", "b", "r", "f", "u"],
                        ["diameter", "PN images", "mimic images", "PN recall", "mimics called PN", "AUC in bin"]))
    fig_bins(st, "size", [("pn_recall", "rec_lo", "rec_hi", "PN recall"), ("mimic_fp", "fp_lo", "fp_hi", "mimics called PN"),
                          ("auc", "auc_lo", "auc_hi", "AUC within bin")], figdir / "by_size.png",
             "catalogue diameter", "rate / AUC", "Classification vs angular size")

    # --- faintness
    snr = arr(rows, "snr")
    ok = snr == snr
    if ok.sum() > 20:
        qs = np.nanpercentile(snr[pn & ok], [25, 50, 75]) if (pn & ok).sum() > 8 else np.nanpercentile(snr[ok], [25, 50, 75])
        e2 = [-np.inf] + list(qs) + [np.inf]
        qi = np.digitize(snr, qs)
        ft = []
        for i in range(4):
            mp, mm = pn & ok & (qi == i), (~pn) & ok & (qi == i)
            rec, rlo, rhi = rate_ci(int((p[mp] >= thr).sum()), int(mp.sum()))
            fpr, flo, fhi = rate_ci(int((p[mm] >= thr).sum()), int(mm.sum()))
            sel = mp | mm
            a = B.auc(y[sel], p[sel])
            alo, ahi = B.group_bootstrap(B.auc, y[sel], p[sel], g[sel], n=args.boot // 2)
            lab = f"Q{i + 1} ({fmt(max(e2[i], float(np.nanmin(snr))), 1)}-{fmt(min(e2[i + 1], float(np.nanmax(snr))), 1)})"
            ft.append(dict(snr=lab, n_pn=int(mp.sum()), n_mimic=int(mm.sum()), pn_recall=rec, rec_lo=rlo, rec_hi=rhi,
                           mimic_fp=fpr, fp_lo=flo, fp_hi=fhi, auc=a, auc_lo=alo, auc_hi=ahi))
        B.write_csv(tabdir / "by_snr.csv", ft)
        out.append("\n### 5c  Are faint objects harder?\n\nsnr = central-disc H-alpha contrast over the surrounding "
                   "sky (detectability_halpha.py); quartiles of the PNe. Mimic snr of star-like types is nominal.\n\n")
        out.append(md_table([dict(s=d["snr"], a=d["n_pn"], b=d["n_mimic"],
                                  r=ci(d["pn_recall"], d["rec_lo"], d["rec_hi"], 2), f=ci(d["mimic_fp"], d["fp_lo"], d["fp_hi"], 2),
                                  u=ci(d["auc"], d["auc_lo"], d["auc_hi"])) for d in ft],
                            ["s", "a", "b", "r", "f", "u"], ["snr quartile", "PN images", "mimic images", "PN recall",
                                                             "mimics called PN", "AUC in quartile"]))
        fig_bins(ft, "snr", [("pn_recall", "rec_lo", "rec_hi", "PN recall"), ("mimic_fp", "fp_lo", "fp_hi", "mimics called PN"),
                             ("auc", "auc_lo", "auc_hi", "AUC within quartile")], figdir / "by_snr.png",
                 "H-alpha snr quartile", "rate / AUC", "Classification vs faintness")
    else:
        out.append("\n### 5c  Faintness\n\nNo snr values (paths.detectability missing): run detectability_halpha.py.\n")

    # --- compact PNe vs stellar mimics
    stellar = np.array([r["subtype"] in B.STELLAR_MIMICS for r in rows])
    compact = pn & (diam < args.compact_arcsec)
    ext = pn & (diam >= args.compact_arcsec)
    other_m = (~pn) & ~stellar
    lines = []
    for lab, a_m, b_m in [("compact PNe vs stellar mimics", compact, stellar), ("extended PNe vs stellar mimics", ext, stellar),
                          ("compact PNe vs other mimics", compact, other_m), ("extended PNe vs other mimics", ext, other_m)]:
        sel = a_m | b_m
        a = B.auc(y[sel], p[sel])
        lo, hi = B.group_bootstrap(B.auc, y[sel], p[sel], g[sel], n=args.boot // 2)
        lines.append(dict(c=lab, n=f"{int(a_m.sum())} / {int(b_m.sum())}", a=ci(a, lo, hi)))
    mc = rate_ci(int((p[compact] < thr).sum()), int(compact.sum()))
    me = rate_ci(int((p[ext] < thr).sum()), int(ext.sum()))
    out.append(f"\n### 5d  Are compact PNe (< {args.compact_arcsec:g}\") confused with stellar mimics "
               f"({', '.join(B.STELLAR_MIMICS)})?\n\n")
    out.append(md_table(lines, ["c", "n", "a"], ["comparison", "images (PN / mimic)", "AUC [95% CI]"]))
    out.append(f"\nMissed PNe: compact {ci(*mc, 2)} vs extended {ci(*me, 2)}.\n")
    try:
        from scipy.stats import fisher_exact
        tab = [[int((p[compact] < thr).sum()), int((p[compact] >= thr).sum())],
               [int((p[ext] < thr).sum()), int((p[ext] >= thr).sum())]]
        orr, pv = fisher_exact(tab)
        out.append(f"Fisher exact test, miss rate compact vs extended: odds ratio {fmt(orr, 2)}, p = {pv:.2g} "
                   f"(images, not objects: treat p as approximate).\n")
    except Exception:
        pass
    if sub_rows:
        out.append(subtype_confusion(sub_rows, args))

    # --- logistic model of errors (adjusted effects)
    out.append(logit_errors(rows, args))

    # --- morphology
    if feats:
        out.append(morphology_section(rows, feats, args, tabdir))
    return "".join(out)


def logit_errors(rows, args):
    """Adjusted effect of size / faintness / survey / defects on mistakes, separately for PNe and mimics."""
    from sklearn.linear_model import LogisticRegression
    s = "\n### 5e  Adjusted effects on mistakes (logistic regression)\n\nOdds ratio of a MISTAKE per 1 SD of each " \
        "predictor (log diameter, log snr), or for IPHAS vs VPHAS+ and defective vs clean, with group-bootstrap 95 % " \
        "intervals. > 1 = more mistakes.\n\n"
    tab = []
    for kind in ("pn", "mimic"):
        rs = [r for r in rows if r["kind"] == kind and r["diam"] == r["diam"] and r["snr"] == r["snr"] and r["diam"] > 0
              and r["snr"] > 0 and (kind == "pn" or r.get("diam_source") == "catalog")]
        if len(rs) < 40:
            continue
        X = np.array([[math.log(r["diam"]), math.log(r["snr"]), r["survey"] == "iphas", r["qc_verdict"] == "defective"]
                      for r in rs], float)
        names = ["log diameter (per SD)", "log snr (per SD)", "IPHAS (vs VPHAS+)", "defective frame"]
        mu, sd = X[:, :2].mean(0), X[:, :2].std(0) + 1e-9
        X[:, :2] = (X[:, :2] - mu) / sd
        err = np.array([(r["p_pn"] < args.threshold) if kind == "pn" else (r["p_pn"] >= args.threshold) for r in rs], int)
        if err.sum() < 5 or err.sum() > len(err) - 5:
            continue
        g = np.array([r["group"] for r in rs])
        fit = lambda Xx, yy: LogisticRegression(C=10.0, max_iter=2000).fit(Xx, yy).coef_[0]
        coef = fit(X, err)
        ug, inv = np.unique(g, return_inverse=True)
        mem = [np.where(inv == i)[0] for i in range(len(ug))]
        rng = np.random.default_rng(0)
        bs = []
        for _ in range(min(args.boot, 300)):
            idx = np.concatenate([mem[i] for i in rng.integers(0, len(ug), len(ug))])
            if 0 < err[idx].sum() < len(idx):
                bs.append(fit(X[idx], err[idx]))
        bs = np.array(bs)
        for j, nm in enumerate(names):
            if X[:, j].std() == 0:
                continue
            tab.append(dict(k=f"{kind} ({'missed' if kind == 'pn' else 'called PN'}, n={len(rs)})", v=nm,
                            o=ci(math.exp(coef[j]), math.exp(np.percentile(bs[:, j], 2.5)),
                                 math.exp(np.percentile(bs[:, j], 97.5)), 2)))
    return s + (md_table(tab, ["k", "v", "o"], ["errors of", "predictor", "odds ratio [95% CI]"]) if tab else "not enough errors / data\n")


def subtype_confusion(sub_rows, args):
    """With the subtype-task model: when a compact PN is mistaken, which class does it go to?"""
    stellar = set(B.STELLAR_MIMICS)
    out = "\nWith the per-type model (train.task=subtype): class assigned to MISCLASSIFIED PNe\n\n"
    res = []
    for lab, cond in (("compact", lambda d: d < args.compact_arcsec), ("extended", lambda d: d >= args.compact_arcsec)):
        wrong = [r for r in sub_rows if r["kind"] == "pn" and r["diam"] == r["diam"] and cond(r["diam"])
                 and r.get("pred_sub") not in ("pn", None, "")]
        n = len(wrong)
        k = sum(r["pred_sub"] in stellar for r in wrong)
        fr = rate_ci(k, n)
        from collections import Counter
        res.append(dict(g=lab, n=n, s=ci(*fr, 2), t=", ".join(f"{a} {b}" for a, b in Counter(r["pred_sub"] for r in wrong).most_common(4))))
    return out + md_table(res, ["g", "n", "s", "t"], ["PNe", "misclassified", "share sent to a stellar class", "top classes"])


def morphology_section(rows, feats, args, tabdir):
    import morphology as MO
    from sklearn.ensemble import HistGradientBoostingClassifier
    s = "\n### 5f  Which H-alpha morphology separates PNe from H II regions?\n\nPer index: AUC of the index alone " \
        "(PN vs H II; 0.5 = no difference, < 0.5 = lower in PNe), medians, and the correlation with the CNN score " \
        "inside each class. Indices are defined in morphology.py.\n\n"
    files = [r["file"] for r in rows]
    fm = {f: feats.get(f, {}) for f in files}
    pn = np.array([r["kind"] == "pn" for r in rows])
    hii = np.array([r["subtype"] == "hii_region" for r in rows])
    g = np.array([r["group"] for r in rows])
    p = arr(rows, "p_pn")
    sel = pn | hii
    t = []
    from scipy.stats import spearmanr
    for f in MO.FEATURES:
        v = np.array([float(fm[x].get(f) or "nan") for x in files])
        ok = sel & (v == v)
        if ok.sum() < 10 or not hii[ok].any() or not pn[ok].any():
            continue
        a = B.auc(pn[ok].astype(int), v[ok])
        lo, hi = B.group_bootstrap(B.auc, pn[ok].astype(int), v[ok], g[ok], n=args.boot // 2)
        rp = spearmanr(v[pn & ok], p[pn & ok]).statistic if (pn & ok).sum() > 5 else float("nan")
        rh = spearmanr(v[hii & ok], p[hii & ok]).statistic if (hii & ok).sum() > 5 else float("nan")
        t.append(dict(index=f, auc=a, lo=lo, hi=hi, sep=abs(a - 0.5), med_pn=float(np.median(v[pn & ok])),
                      med_hii=float(np.median(v[hii & ok])), rho_pn=rp, rho_hii=rh))
    t.sort(key=lambda d: -d["sep"])
    B.write_csv(tabdir / "morphology_pn_vs_hii.csv", t)
    s += md_table([dict(i=d["index"], a=ci(d["auc"], d["lo"], d["hi"]), m1=fmt(d["med_pn"], 2), m2=fmt(d["med_hii"], 2),
                        r1=fmt(d["rho_pn"], 2), r2=fmt(d["rho_hii"], 2)) for d in t],
                  ["i", "a", "m1", "m2", "r1", "r2"],
                  ["index", "AUC PN vs H II [95% CI]", "median PN", "median H II", "rho(CNN) in PNe", "rho(CNN) in H II"])

    # hard mimics: what makes the false alarms PN-like
    s += "\n### 5g  What makes the hard mimics look like PNe?\n\nFor each mimic type: indices whose distribution in " \
         "the mimics CALLED PN moves furthest toward the PNe compared with the same type's correctly rejected " \
         "images (shift = (median FP - median TN) / (median PN - median TN); 1 = FP look like PNe, 0 = like the " \
         "rest of their type). Only types with >= 5 false alarms.\n\n"
    rows2 = []
    thr = args.threshold
    for st in sorted({r["subtype"] for r in rows if r["kind"] == "mimic"}):
        m = np.array([r["subtype"] == st for r in rows])
        fp, tn = m & (p >= thr), m & (p < thr)
        if fp.sum() < 5 or tn.sum() < 5:
            continue
        shifts = []
        for f in MO.FEATURES:
            v = np.array([float(fm[x].get(f) or "nan") for x in files])
            a, b, c = np.nanmedian(v[fp]), np.nanmedian(v[tn]), np.nanmedian(v[pn])
            if c != b and np.isfinite([a, b, c]).all():
                shifts.append((f, (a - b) / (c - b)))
        shifts.sort(key=lambda z: -z[1])
        rows2.append(dict(t=st, n=f"{int(fp.sum())} / {int(m.sum())}",
                          s=", ".join(f"{f} {v:.2f}" for f, v in shifts[:4])))
    s += md_table(rows2, ["t", "n", "s"], ["mimic type", "called PN / all", "most PN-like indices (shift)"]) if rows2 else "too few false alarms per type\n"

    # morphology-only classifier, PN vs H II
    X = np.array([[float(fm[x].get(f) or "nan") for f in MO.FEATURES] for x in files])
    folds = sorted({r["fold"] for r in rows})
    pp = np.full(len(rows), np.nan)
    fold = np.array([r["fold"] for r in rows])
    for k in folds:
        te = sel & (fold == k)
        tr = sel & (fold != k)
        if tr.sum() < 20 or te.sum() < 5:
            continue
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0).fit(X[tr], pn[tr])
        pp[te] = clf.predict_proba(X[te])[:, 1]
    ok = sel & (pp == pp)
    if ok.sum() > 10:
        a = B.auc(pn[ok].astype(int), pp[ok])
        lo, hi = B.group_bootstrap(B.auc, pn[ok].astype(int), pp[ok], g[ok], n=args.boot // 2)
        a2 = B.auc(pn[ok].astype(int), p[ok])
        lo2, hi2 = B.group_bootstrap(B.auc, pn[ok].astype(int), p[ok], g[ok], n=args.boot // 2)
        s += (f"\nPN vs H II only, same held-out images: morphology indices alone (boosted trees, each fold trained on "
              f"the other CV folds) AUC {ci(a, lo, hi)}; reference CNN AUC {ci(a2, lo2, hi2)}.\n")
    return s


def cam_section(root, model, args, figdir, tabdir):
    from gradcam_cls import REGIONS
    paths = sorted(glob.glob(str(root / model / "cv" / "fold*" / "cam_regions.csv")))
    if not paths:
        return f"\n## 6  Grad-CAM\n\nNo cam_regions.csv for {model}: run gradcam_cls.py on its cv folds.\n"
    rows = []
    for pth in paths:
        for r in B.read_csv(pth):
            for k in list(r):
                if k.startswith(("cam_", "area_", "enrich_", "drop_")) or k in ("y", "correct", "obj_from_catalog"):
                    r[k] = float(r[k]) if r[k] not in ("", None) else float("nan")
            rows.append(r)
    s = f"\n## 6  Where does {model} look? (Grad-CAM, {len(rows)} held-out images, {len(paths)} folds)\n\n" \
        "CAM share = fraction of the attention in the region; enrichment = CAM share / area share (1 = chance). " \
        "Regions are exclusive; see gradcam_cls.py for definitions.\n\n"
    t, groups = [], []
    for lab, cond in (("PN, correct", lambda r: r["kind"] == "pn" and r["correct"] == 1),
                      ("PN, missed", lambda r: r["kind"] == "pn" and r["correct"] == 0),
                      ("mimic, correct", lambda r: r["kind"] == "mimic" and r["correct"] == 1),
                      ("mimic, called PN", lambda r: r["kind"] == "mimic" and r["correct"] == 0)):
        rs = [r for r in rows if cond(r)]
        if not rs:
            continue
        d = dict(group=f"{lab} (n={len(rs)})")
        en = []
        for n in REGIONS:
            c = np.nanmean([r[f"cam_{n}"] for r in rs])
            e = np.nanmean([r[f"enrich_{n}"] for r in rs])
            d[n] = f"{c:.2f} (x{e:.1f})"
            en.append(e)
        d["deletion"] = f"{np.nanmean([r['drop_top'] for r in rs]):.3f} / {np.nanmean([r['drop_random'] for r in rs]):.3f}"
        t.append(d)
        groups.append((lab, en))
    s += md_table(t, ["group"] + REGIONS + ["deletion"], ["images"] + REGIONS + ["prob. drop top-20% / random"])
    fig_cam(REGIONS, groups[:4], figdir / "cam_enrichment.png")
    dfx = [r for r in rows if r.get("qc_verdict") == "defective"]
    cl = [r for r in rows if r.get("qc_verdict") == "ok"]
    if dfx and cl:
        s += (f"\nAttention on survey artifacts: defective frames {np.nanmean([r['cam_artifact'] for r in dfx]):.3f} of the CAM "
              f"(artifact area {np.nanmean([r['area_artifact'] for r in dfx]):.3f}); clean frames "
              f"{np.nanmean([r['cam_artifact'] for r in cl]):.3f} (area {np.nanmean([r['area_artifact'] for r in cl]):.3f}; "
              f"clean frames only have reflect-padding there).\n")
    for kind in ("pn", "mimic"):
        from collections import Counter
        c = Counter(r["dominant"] for r in rows if r["kind"] == kind)
        n = sum(c.values())
        if n:
            s += f"\nDominant region, {kind}: " + ", ".join(f"{k} {v / n:.0%}" for k, v in c.most_common()) + "."
    s += f"\n\nObject mask from catalogue disc (no emission found) for {np.mean([r['obj_from_catalog'] for r in rows]):.0%} of images.\n"
    return s


def survey_probe(root, model):
    """Can the survey / a defect be read off the embeddings? (grouped CV within each held-out fold)"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    res = {}
    for target in ("survey", "qc_verdict"):
        aucs = []
        for pth in sorted(glob.glob(str(root / model / "cv" / "fold*" / "embeddings.npz"))):
            z = np.load(pth, allow_pickle=True)
            pr = {r["file"]: r for r in B.read_csv(Path(pth).parent / "predictions.csv")}
            files = [str(f) for f in z["files"]]
            X = z["feats"].astype(np.float32)
            lab = np.array([pr[f][target] for f in files])
            keep = np.isin(lab, ["iphas", "vphas"] if target == "survey" else ["ok", "defective"])
            if keep.sum() < 40:
                continue
            yv = (lab[keep] == ("iphas" if target == "survey" else "defective")).astype(int)
            if yv.min() == yv.max() or min(yv.sum(), len(yv) - yv.sum()) < 10:
                continue
            Xk, gk = X[keep], np.array([pr[f]["group"] for f in np.array(files)[keep]])
            Xk = (Xk - Xk.mean(0)) / (Xk.std(0) + 1e-6)
            pp = np.zeros(len(yv))
            for tr, te in GroupKFold(5).split(Xk, yv, gk):
                pp[te] = LogisticRegression(C=0.1, max_iter=3000).fit(Xk[tr], yv[tr]).predict_proba(Xk[te])[:, 1]
            aucs.append(B.auc(yv, pp))
        res[target] = (float(np.mean(aucs)), len(aucs)) if aucs else (float("nan"), 0)
    return res


def detector_section(runs, args):
    """1b: the Faster R-CNN against each CNN classifier on exactly the same held-out images (paired)."""
    dets = [m for m in runs if m.startswith("detector__") and "cv" in runs[m]]
    if not dets:
        return "\n### 1b  Detector vs classifiers\n\nNo detector predictions (comparison off).\n"
    out = ["\n### 1b  Detector vs classifiers (paired, same held-out images)\n\n"]
    for dm in dets:
        drows = runs[dm]["cv"]
        y = arr(drows, "y").astype(int)
        found = arr(drows, "det_found") if "det_found" in drows[0] else (arr(drows, "p_pn") > 0).astype(float)
        fp, fm = found[y == 1], found[y == 0]
        out.append(f"{dm}: the detector put a box (any class, IoU >= 0.1) on {fmt(fp.mean())} of PN frames and "
                   f"{fmt(fm.mean())} of mimic frames; frames without a box get P(PN) = 0.\n\n")
        tab = []
        for m in sorted(runs):
            if not m.startswith(("main__", "rgb__")) or "cv" not in runs[m]:
                continue
            d, lo, hi = paired_auc_diff(runs[m]["cv"], drows, args.boot // 2)
            tab.append(dict(m=m, d=ci(d, lo, hi), inp="H-alpha only" if m.startswith("main__") else "composite (same input as detector)"))
        if "p_pn_rel" in drows[0]:
            alt = [dict(r, p_pn=r["p_pn_rel"]) for r in drows]
            a = B.auc(y, arr(alt, "p_pn"))
            out.append(f"Alternative detector score P(PN) / (P(PN) + P(mimic)) at the box: AUC {fmt(a)} "
                       f"(the leaderboard uses the PN-class score).\n\n")
        if tab:
            out.append(md_table(tab, ["m", "inp", "d"], ["classifier", "classifier input", f"AUC(classifier) - AUC({dm}) [95% CI]"]))
    out.append("\nThe detector sees the whole 512 px (H-alpha, r, i) composite frame and must also find the object; the "
               "classifiers get an object-centred crop of the labelled box. rgb__* is therefore the like-for-like input "
               "comparison, main__* the H-alpha-only one.\n")
    return "".join(out)


def test_section(runs, lb, args, ref):
    """1c: the locked test set (each model trained once on all dev data, scored once). Same metrics as CV, plus the
    CV AUC of the same model so a drop on unseen sky is visible."""
    tm = [m for m in runs if "test" in runs[m]]
    if not tm:
        return "\n### 1c  Locked test set\n\nNot run yet.\n"
    cv_auc = {x["model"]: x for x in lb}
    rows = []
    for m in tm:
        x = metric_row(runs[m]["test"], args.boot)
        x["model"] = m
        rows.append(x)
    rows.sort(key=lambda x: -x["auc"])
    refm = ref if ref in runs and "test" in runs[ref] else rows[0]["model"]
    tab = []
    for x in rows:
        m = x["model"]
        d = "ref" if m == refm else ci(*paired_auc_diff(runs[m]["test"], runs[refm]["test"], args.boot // 2))
        cv = cv_auc.get(m)
        tab.append(dict(m=m, n=x["n"], a=ci(x["auc"], x["auc_lo"], x["auc_hi"]), b=fmt(x["bal_acc"]),
                        r=fmt(x["pn_recall_at_5pct_fpr"]), c=fmt(cv["auc"]) if cv else "-",
                        g=fmt(x["auc"] - cv["auc"]) if cv else "-", d=d))
    out = ["\n### 1c  Locked test set (each model trained once on all development data, scored once)\n\n"]
    out.append(md_table(tab, ["m", "n", "a", "b", "r", "c", "g", "d"],
                        ["model", "test images", "AUC [95% CI]", "balanced acc @0.5", "PN recall @5% mimic FPR",
                         "CV AUC (same model)", "test - CV", f"dAUC vs {refm} [95% CI]"]))
    out.append("\nNo choice (models, thresholds, settings) was made on these images. A test AUC close to the CV AUC means the "
               "cross-validation estimate held up on sky blocks never seen in training or selection.\n")
    return "".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config_bench.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--ref", default=None, help="model folder for error analysis / CAM, e.g. main__convnext_tiny")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--compact-arcsec", type=float, default=5.0)
    ap.add_argument("--boot", type=int, default=None)
    args = ap.parse_args()
    cfg = B.load_config(args.config, args.set)
    args.boot = args.boot or cfg["eval"].get("bootstrap", 1000)
    root = Path(cfg["paths"]["runs_dir"]) / cfg["experiment"]
    rep_dir = root / "report"
    tabdir, figdir = rep_dir / "tables", rep_dir / "figures"
    tabdir.mkdir(parents=True, exist_ok=True)
    figdir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(root)
    if not runs:
        raise SystemExit(f"no predictions under {root}")
    # QC verdicts are re-read from the CURRENT qc_report_*.csv, so a QC re-run (e.g. with a better detector) applies
    # to old predictions without retraining. Predictions made before the QC existed carry stale verdicts.
    qc = B._read_qc(cfg["paths"].get("qc_reports"))
    if qc:
        n_def = 0
        for d in runs.values():
            for rows in d.values():
                for r in rows:
                    q = qc.get(r["file"])
                    if q:
                        r["qc_verdict"], r["qc_category"] = q["qc_verdict"], q["qc_category"]
        n_def = sum(1 for v in qc.values() if v["qc_verdict"] == "defective")
        print(f"QC verdicts refreshed from {len(qc)} report rows: {n_def} defective")
    feats = {r["file"]: r for r in B.read_csv("features.csv")} if os.path.exists("features.csv") else {}
    R = ["# PN vs mimic on H-alpha cutouts: benchmark report\n\n",
         f"Runs: {root}. All numbers are on held-out images only; intervals are 95 % group bootstrap "
         f"({args.boot} resamples, both crops of an object resampled together).\n"]

    # 1 leaderboard
    lb = []
    for model, d in runs.items():
        if "cv" not in d:
            continue
        m = metric_row(d["cv"], args.boot)
        m["model"] = model
        lb.append(m)
    lb.sort(key=lambda x: -x["auc"])
    cnn = [x for x in lb if not x["model"].startswith(("baseline_", "detector")) and x["model"].startswith("main__")]
    ref = args.ref or (cnn[0]["model"] if cnn else lb[0]["model"])
    for x in lb:
        x["diff"] = paired_auc_diff(runs[x["model"]]["cv"], runs[ref]["cv"], args.boot // 2) if x["model"] != ref else None
    B.write_csv(tabdir / "leaderboard_cv.csv", [{k: v for k, v in x.items() if k != "diff"} for x in lb])
    R.append(f"\n## 1  Leaderboard, grouped + stratified CV (reference: {ref})\n\n")
    R.append(md_table([dict(m=x["model"], n=f"{x['n']} ({x['folds']})", a=ci(x["auc"], x["auc_lo"], x["auc_hi"]),
                            f=f"{fmt(x['fold_auc_mean'])} ± {fmt(x['fold_auc_sd'])}", b=fmt(x["bal_acc"]),
                            r=fmt(x["pn_recall_at_5pct_fpr"]),
                            d="ref" if x["diff"] is None else ci(*x["diff"]))
                       for x in lb], ["m", "n", "a", "f", "b", "r", "d"],
                      ["model", "images (folds)", "AUC [95% CI]", "fold AUC mean ± sd", "balanced acc @0.5",
                       "PN recall @5% mimic FPR", "ΔAUC vs ref [95% CI]"]))
    det_exp = cfg["paths"].get("detector_experiment") or ""
    R.append("\nbaseline_* = no CNN (see baselines_cls.py); detector__* = the Faster R-CNN's best PN-class score at the "
             f"labelled box (0 if it found nothing there; detector run: {det_exp}). main__* = H-alpha channel, "
             "object-centred crop; rgb__* = full (H-alpha, r, i) composite crop.\n")
    R.append(detector_section(runs, args))
    R.append(test_section(runs, lb, args, ref))
    fig_roc([(x["model"], runs[x["model"]]["cv"]) for x in lb if not x["model"].startswith("baseline_")
             or x["model"] in ("baseline_meta+size__gbm", "baseline_morphology__gbm")], figdir / "roc_cv.png")

    # 2 survey hold-out
    st = []
    for model, d in runs.items():
        for sp in ("survey_to_iphas", "survey_to_vphas"):
            if sp not in d:
                continue
            rows = d[sp]
            y, p = arr(rows, "y").astype(int), arr(rows, "p_pn")
            a = B.auc(y, p)
            lo, hi = B.group_bootstrap(B.auc, y, p, np.array([r["group"] for r in rows]), n=args.boot // 2)
            target = sp.split("_")[-1]
            cvr = [r for r in d.get("cv", []) if r["survey"] == target]
            a_cv = B.auc(arr(cvr, "y").astype(int), arr(cvr, "p_pn")) if cvr else float("nan")
            st.append(dict(model=model, design=f"train {'VPHAS+' if target == 'iphas' else 'IPHAS'} -> test {target.upper()}",
                           n=len(rows), auc=ci(a, lo, hi), cv=fmt(a_cv)))
    R.append("\n## 2  External test across surveys and sky (train on one survey, test on the other)\n\n")
    R.append(md_table(st, ["model", "design", "n", "auc", "cv"],
                      ["model", "design", "test images", "AUC [95% CI]", "CV AUC on that survey's images"])
             if st else "No survey_to_* runs yet.\n")
    R.append("\nA large drop from the CV column to the external column means the model leans on survey-specific "
             "appearance (pixel scale, depth, PSF, background) rather than nebular morphology.\n")

    # 3 controls
    R.append("\n## 3  Leakage and shortcut controls\n\n")
    ctrl = []
    by_model = {x["model"]: x for x in lb}
    for model, d in runs.items():
        if "random_leaky" in d and "cv" in d:
            a_l = B.auc(arr(d["random_leaky"], "y").astype(int), arr(d["random_leaky"], "p_pn"))
            ctrl.append(dict(c="image-level random split (ignores objects / sky)", m=model,
                             v=f"AUC {fmt(a_l)} vs grouped {fmt(by_model[model]['auc'])} (gap {fmt(a_l - by_model[model]['auc'])})"))
    for model, x in by_model.items():
        if model.startswith("bgonly__"):
            ctrl.append(dict(c="background only (object masked with sky noise)", m=model,
                             v=f"AUC {ci(x['auc'], x['auc_lo'], x['auc_hi'])}"))
        if model.startswith("objonly__"):
            ctrl.append(dict(c="object only (surroundings masked)", m=model, v=f"AUC {ci(x['auc'], x['auc_lo'], x['auc_hi'])}"))
        if model.startswith("baseline_"):
            ctrl.append(dict(c=f"no CNN: {model.split('__')[0].replace('baseline_', '')} features", m=model,
                             v=f"AUC {ci(x['auc'], x['auc_lo'], x['auc_hi'])}"))
    for model in [m for m in runs if m.startswith("main__")]:
        pr = survey_probe(root, model)
        if pr["survey"][1]:
            ctrl.append(dict(c="survey decodable from CNN embedding (linear probe, grouped CV)", m=model,
                             v=f"AUC {fmt(pr['survey'][0])} over {pr['survey'][1]} folds"))
        if pr["qc_verdict"][1]:
            ctrl.append(dict(c="defective frame decodable from CNN embedding", m=model,
                             v=f"AUC {fmt(pr['qc_verdict'][0])} over {pr['qc_verdict'][1]} folds"))
    R.append(md_table(ctrl, ["c", "m", "v"], ["control", "model", "result"]) if ctrl else "No control runs yet.\n")
    R.append("\nReading: background-only and metadata/acquisition AUCs near 0.5 mean the surroundings, survey and "
             "position carry little class information; a large random-split gap means duplicates/neighbours would "
             "have inflated an ungrouped benchmark. A decodable survey is expected (different pixel scales); it only "
             "matters if the external test (section 2) also drops.\n")

    # 4 defects
    R.append("\n## 4  Defective vs clean images\n\n")
    dt = []
    for model, d in runs.items():
        rows = d.get("cv")
        if not rows or model.startswith(("baseline_", "detector")):
            continue
        line = dict(model=model)
        for q in ("ok", "defective"):
            rs = [r for r in rows if r["qc_verdict"] == q]
            line[q] = f"{fmt(B.auc(arr(rs, 'y').astype(int), arr(rs, 'p_pn')))} (n={len(rs)})" if rs else "-"
        y, p = arr(rows, "y").astype(int), arr(rows, "p_pn")
        for kd in B.DEFECT_TYPES:
            k = f"p_pn_inj_{kd}"
            if k in rows[0] and rows[0][k] == rows[0][k]:
                pi = arr(rows, k)
                line[kd] = f"{fmt(B.auc(y, pi))} (|Δp| {np.mean(np.abs(pi - p)):.3f})"
        dt.append(line)
    if dt:
        R.append(md_table(dt, ["model", "ok", "defective"] + list(B.DEFECT_TYPES),
                          ["model", "AUC on QC-clean frames", "AUC on defective frames"] +
                          [f"AUC with injected {k}" for k in B.DEFECT_TYPES]))
    R.append("\nclean__* = trained on QC-clean frames only (train.train_filter=clean); compare with main__* of the same "
             "architecture. Injected defects are pasted outside the object; |Δp| = mean change in P(PN).\n")

    # 5 error analysis
    R.append(f"\n## 5  Error analysis ({ref}, threshold P(PN) = {args.threshold})\n\n")
    sub = next((m for m in runs if m.startswith("subtype__")), None)
    R.append(error_analysis(runs[ref]["cv"], feats, args, R, tabdir, figdir, runs[sub]["cv"] if sub else None))

    # 6 CAM
    R.append(cam_section(root, ref, args, figdir, tabdir))
    for m in [m for m in runs if m.startswith("main__") and m != ref]:
        if glob.glob(str(root / m / "cv" / "fold*" / "cam_regions.csv")):
            R.append(cam_section(root, m, args, figdir, tabdir).replace("## 6", "### 6 (other model)"))

    R.append("\n## Figures\n\n" + "\n".join(f"![{p.stem}](figures/{p.name})" for p in sorted(figdir.glob("*.png"))) + "\n")
    (rep_dir / "report.md").write_text("".join(R))
    print("".join(R)[:3000])
    print(f"\n... full report: {rep_dir / 'report.md'}")


if __name__ == "__main__":
    main()
