#!/usr/bin/env python3
"""
Precision-recall and calibration analysis of EXISTING predictions (CPU, seconds; no retraining, no test set).

    python analyze_pr_calibration.py --roots runs_bench/bench_v2_clean runs_bench/bench_v3_seeds --out runs_bench/bench_v3_seeds/report_prcal
    # optional: also the compact-object set, scored with calibrators fitted on the CV predictions
    python analyze_pr_calibration.py --roots ... --compact-csv compact_eval/predictions_compact.csv --out ...

Why this is not just AUC. The benchmark is about 60 % PNe, but a real candidate list holds far fewer PNe than mimics, and precision
depends on that ratio. So precision-recall results are given for a stated MIMIC : PN ratio (the CV set's own ratio, 1:1, 10:1, 100:1),
obtained by reweighting the mimic images; the ROC curve (and so recall at a given false-positive rate) does not change.

  PR      average precision (AP), precision at 90 / 95 % recall, recall at 90 / 95 / 99 % precision, per mimic:PN ratio
  CAL     Brier score, log-loss, expected calibration error (ECE, 15 equal-count bins, weighted), reliability bins, for
          raw probabilities and for two recalibrations fitted on OTHER folds only (cross-fitted, so the numbers are honest):
          T = temperature scaling (logit / T), Platt = a * logit + b.
          Evaluated at the CV set's own PN fraction ("natural") and at a 50:50 prior (the training prior, class-balanced sampling).
Models are trained with balanced sampling and label smoothing 0.05, so raw probabilities are expected to be compressed away from 0/1 and
to assume a 50:50 prior; they are scores, not posterior probabilities for a real candidate list. Intervals resample whole objects.
"""
import argparse
from collections import OrderedDict

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import v3_common as C

EPS = 1e-6
RATIOS = [("cv", None), ("1:1", 1.0), ("10:1", 10.0), ("100:1", 100.0)]
NBINS = 15


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def roc(y, s):
    """TPR / FPR at every distinct threshold (score >= t), starting at (0, 0)."""
    y, s = np.asarray(y), np.asarray(s, float)
    o = np.argsort(-s, kind="mergesort")
    y, s = y[o], s[o]
    tp, fp = np.cumsum(y == 1), np.cumsum(y == 0)
    last = np.r_[s[1:] != s[:-1], True]
    return np.r_[0.0, fp[last] / max((y == 0).sum(), 1)], np.r_[0.0, tp[last] / max((y == 1).sum(), 1)]


def pr_metrics(y, s, ratio=None):
    """ratio = mimics per PN in the assumed population (None = the evaluation set's own ratio)."""
    fpr, tpr = roc(y, s)
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    r = n0 / n1 if ratio is None else ratio
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(tpr + r * fpr > 0, tpr / (tpr + r * fpr), 1.0)
    ap = float(np.sum(np.diff(tpr) * prec[1:]))
    out = dict(ap=ap)
    for rc in (0.90, 0.95):
        ok = tpr >= rc
        out[f"prec@rec{int(rc * 100)}"] = float(prec[ok].max()) if ok.any() else np.nan
    for pc in (0.90, 0.95, 0.99):
        ok = prec >= pc
        out[f"rec@prec{int(pc * 100)}"] = float(tpr[ok].max()) if ok.any() else 0.0
    return out


def weights(y, prior):
    """per-sample weights giving PN fraction `prior` (None = natural)."""
    w = np.ones(len(y))
    if prior is not None:
        n1, n0 = (y == 1).sum(), (y == 0).sum()
        w[y == 1], w[y == 0] = prior / n1, (1 - prior) / n0
        w *= len(y) / w.sum()
    return w


def cal_metrics(y, p, w, nb=NBINS):
    p = np.clip(p, EPS, 1 - EPS)
    brier = np.sum(w * (p - y) ** 2) / w.sum()
    nll = -np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))) / w.sum()
    o = np.argsort(p, kind="mergesort")
    bins = np.array_split(o, nb)
    ece, rows = 0.0, []
    for b in bins:
        if len(b) == 0:
            continue
        wb = w[b].sum()
        conf, acc = np.sum(w[b] * p[b]) / wb, np.sum(w[b] * y[b]) / wb
        ece += wb / w.sum() * abs(conf - acc)
        rows.append((conf, acc, wb / w.sum(), len(b)))
    return dict(brier=float(brier), nll=float(nll), ece=float(ece)), rows


def fit_T(z, y, w):
    f = lambda lt: -np.sum(w * (y * np.log(np.clip(sig(z / np.exp(lt[0])), EPS, 1)) + (1 - y) * np.log(np.clip(1 - sig(z / np.exp(lt[0])), EPS, 1))))
    return np.exp(minimize(f, [0.0], method="Nelder-Mead").x[0])


def fit_platt(z, y, w):
    def f(ab):
        q = np.clip(sig(ab[0] * z + ab[1]), EPS, 1 - EPS)
        return -np.sum(w * (y * np.log(q) + (1 - y) * np.log(1 - q)))
    return minimize(f, [1.0, 0.0], method="BFGS").x


def crossfit(d, prior):
    """cross-fitted calibrated probabilities: fold k is scored with a calibrator fitted on the other folds (same prior weights)."""
    z, y, fold = logit(d["p_pn"].values), d["y"].values, d["fold"].values
    pT, pP = np.full(len(d), np.nan), np.full(len(d), np.nan)
    Ts, abs_ = [], []
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        w = weights(y[tr], prior)
        T = fit_T(z[tr], y[tr], w)
        ab = fit_platt(z[tr], y[tr], w)
        pT[te], pP[te] = sig(z[te] / T), sig(ab[0] * z[te] + ab[1])
        Ts.append(T)
        abs_.append(ab)
    return pT, pP, Ts, abs_


def model_series(d, seeds):
    """one (y, p, group, fold, survey) frame per seed for one (variant, arch)."""
    out = []
    for s in seeds:
        g = d[d.seed == s].sort_values("file").reset_index(drop=True)
        if len(g):
            out.append(g)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--out", default="report_prcal")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0], help="seeds to average the metrics over (default: the original seed 0)")
    ap.add_argument("--models", nargs="+", default=None, help="restrict to variant__arch, e.g. main__convnext_tiny rgb__convnext_tiny")
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--compact-csv", default=None, help="predictions_compact.csv from compact_eval: scored with calibrators fitted on all CV folds")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    D = C.load_predictions(a.roots, "cv")
    keys = sorted(D.groupby(["variant", "arch"]).groups, key=lambda k: (k[1], C.ORDER.index(k[0])))
    if a.models:
        keys = [k for k in keys if f"{k[0]}__{k[1]}" in a.models]
    rng = np.random.default_rng(a.seed)
    txt, P = [], None
    P = txt.append
    pr_rows, cal_rows, rel_rows = [], [], []
    curves = OrderedDict()
    P(f"PRECISION-RECALL AND CALIBRATION  (4-fold grouped CV, seeds {a.seeds}, metrics averaged over seeds; intervals resample objects)\n")

    for (v, arch) in keys:
        d = D[(D.variant == v) & (D.arch == arch)]
        series = model_series(d, [s for s in a.seeds if s in set(d.seed)])
        if not series:
            continue
        name = f"{v}__{arch}"
        y0 = series[0]["y"].values
        n1, n0 = int((y0 == 1).sum()), int((y0 == 0).sum())
        P(f"=== {name}   {len(y0)} images  ({n1} PN, {n0} mimic;  CV ratio {n0 / n1:.2f} mimics per PN);  seeds used: {len(series)}")
        members = C.group_index(series[0]["group"].values)

        def pr_for(idx, ratio):
            ms = [pr_metrics(g["y"].values[idx], g["p_pn"].values[idx], ratio) for g in series]
            return {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}

        full = np.arange(len(y0))
        boots = {rn: [pr_for(C.boot_indices(members, rng), r) for _ in range(a.boot)] for rn, r in RATIOS}
        P(f"  PRECISION-RECALL   (mimics per PN: cv = {n0 / n1:.2f}, then 1, 10, 100)")
        P(f"  {'ratio':>6s} {'AP':>20s} {'prec@rec90':>10s} {'prec@rec95':>10s} {'rec@prec90':>10s} {'rec@prec95':>10s} {'rec@prec99':>10s}")
        for rn, r in RATIOS:
            m = pr_for(full, r)
            lo, hi = C.ci([b["ap"] for b in boots[rn]])
            P(f"  {rn:>6s} {m['ap']:7.3f} [{lo:.3f}, {hi:.3f}] {m['prec@rec90']:10.3f} {m['prec@rec95']:10.3f} "
              f"{m['rec@prec90']:10.3f} {m['rec@prec95']:10.3f} {m['rec@prec99']:10.3f}")
            pr_rows.append(dict(model=name, ratio=rn, ap_lo=lo, ap_hi=hi, **m))
        # PR curve at the CV ratio (first series) for the figure
        fpr, tpr = roc(y0, series[0]["p_pn"].values)
        curves[name] = (tpr, np.where(tpr + n0 / n1 * fpr > 0, tpr / np.maximum(tpr + n0 / n1 * fpr, 1e-12), 1.0))

        # calibration
        P("  CALIBRATION  (ECE / Brier / log-loss; lower is better)")
        P(f"  {'prior':>9s} {'calibration':>12s} {'ECE':>8s} {'Brier':>8s} {'logloss':>8s}")
        for pname, prior in (("natural", None), ("50:50", 0.5)):
            res = {}
            for g in series:
                pT, pP, Ts, abs_ = crossfit(g, prior)
                yy, ww = g["y"].values, weights(g["y"].values, prior)
                for cname, pp in (("raw", g["p_pn"].values), ("T-scaled", pT), ("Platt", pP)):
                    m, rows = cal_metrics(yy, pp, ww)
                    res.setdefault(cname, []).append(m)
                    if g is series[0]:
                        for r_ in rows:
                            rel_rows.append(dict(model=name, prior=pname, calibration=cname, conf=r_[0], acc=r_[1], weight=r_[2], n=r_[3]))
            for cname in ("raw", "T-scaled", "Platt"):
                m = {k: float(np.mean([x[k] for x in res[cname]])) for k in res[cname][0]}
                P(f"  {pname:>9s} {cname:>12s} {m['ece']:8.4f} {m['brier']:8.4f} {m['nll']:8.4f}")
                cal_rows.append(dict(model=name, prior=pname, calibration=cname, **m))
            if prior is None:
                P(f"            fitted T per fold: {', '.join(f'{t:.2f}' for t in Ts)};  Platt (a, b): "
                  f"{'; '.join(f'({x[0]:.2f}, {x[1]:+.2f})' for x in abs_)}   [last seed]")
        # ECE interval for raw / T-scaled at the natural prior
        eb = {"raw": [], "T-scaled": []}
        g = series[0]
        pT, _, _, _ = crossfit(g, None)
        for _ in range(a.boot):
            ix = C.boot_indices(members, rng)
            for cname, pp in (("raw", g["p_pn"].values), ("T-scaled", pT)):
                eb[cname].append(cal_metrics(g["y"].values[ix], pp[ix], np.ones(len(ix)))[0]["ece"])
        P("  ECE (natural prior, first seed) 95 % interval: " + "; ".join(f"{k} [{C.ci(vv)[0]:.4f}, {C.ci(vv)[1]:.4f}]" for k, vv in eb.items()))
        mean_p_pn = float(series[0]["p_pn"][series[0]["y"] == 1].mean())
        mean_p_mim = float(series[0]["p_pn"][series[0]["y"] == 0].mean())
        P(f"  mean P(PN): PNe {mean_p_pn:.3f}, mimics {mean_p_mim:.3f}\n")

    pd.DataFrame(pr_rows).to_csv(a.out + "_pr.csv", index=False)
    pd.DataFrame(cal_rows).to_csv(a.out + "_calibration.csv", index=False)
    pd.DataFrame(rel_rows).to_csv(a.out + "_reliability_bins.csv", index=False)

    # ------------------------------------------------------------------ compact objects, calibrators from CV
    if a.compact_csv:
        K = pd.read_csv(a.compact_csv)
        score = "p_unseen"
        K = K[K[score].notna() & K["y"].isin([0, 1])]
        P("COMPACT OBJECTS (2-6 arcsec): CV-fitted calibrators applied, no refitting on the compact set\n"
          "  Prior for the compact set is arbitrary (it was built to roughly balance classes), so the 50:50 weights are used.\n")
        P(f"  {'model':26s} {'n PN/mim':>9s} {'AP(1:1)':>8s} {'rec@prec95 10:1':>16s}  {'ECE raw':>8s} {'ECE T':>8s} {'ECE Platt':>9s}  {'mean P PN / mim':>16s}")
        for (v, arch) in keys:
            kk = K[(K.variant == v) & (K.arch == arch)]
            if kk.empty:
                continue
            d = D[(D.variant == v) & (D.arch == arch) & (D.seed == 0)]
            z, y, w = logit(d["p_pn"].values), d["y"].values, weights(d["y"].values, 0.5)
            T, ab = fit_T(z, y, w), fit_platt(z, y, w)
            yk, pk = kk["y"].values.astype(int), kk[score].values
            zk = logit(pk)
            ww = weights(yk, 0.5)
            ece = [cal_metrics(yk, p_, ww)[0]["ece"] for p_ in (pk, sig(zk / T), sig(ab[0] * zk + ab[1]))]
            m1, m10 = pr_metrics(yk, pk, 1.0), pr_metrics(yk, pk, 10.0)
            P(f"  {v + '__' + arch:26s} {int((yk == 1).sum()):4d}/{int((yk == 0).sum()):<4d} {m1['ap']:8.3f} {m10['rec@prec95']:16.3f}  "
              f"{ece[0]:8.4f} {ece[1]:8.4f} {ece[2]:9.4f}  {pk[yk == 1].mean():7.3f} / {pk[yk == 0].mean():.3f}")
        P("\n  These use all compact objects, unmatched in S/N. Brightness matching is done by compact_eval/match_and_score.py; "
          "apply this script to its matched subset if the matched-set precision is needed.")

    P("\nReading guide: a model with a high AUC can still have poor precision at a realistic mimic:PN ratio. Compare AP at 1:1 with 10:1 and 100:1. "
      "ECE near 0.02 or below is well calibrated; cross-fitted T/Platt that cut the ECE show that the ranking is fine and only the "
      "probability scale needs adjusting. The locked test set is not used.")
    open(a.out + ".txt", "w").write("\n".join(txt) + "\n")
    print("\n".join(txt))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        for name, (rec, prec) in curves.items():
            ax[0].plot(rec, prec, lw=1.2, label=name)
        ax[0].set_xlabel("recall (PN)"); ax[0].set_ylabel("precision (CV mimic:PN ratio)"); ax[0].set_ylim(0.5, 1.01); ax[0].grid(alpha=0.3)
        ax[0].legend(fontsize=6)
        rb = pd.DataFrame(rel_rows)
        rb = rb[(rb.prior == "natural") & (rb.calibration == "raw")]
        for name, g in rb.groupby("model"):
            ax[1].plot(g["conf"], g["acc"], marker="o", ms=3, lw=1, label=name)
        ax[1].plot([0, 1], [0, 1], "k--", lw=0.8)
        ax[1].set_xlabel("mean predicted P(PN) in bin"); ax[1].set_ylabel("observed PN fraction"); ax[1].grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(a.out + ".png", dpi=150)
    except ImportError:
        print("matplotlib not installed: figure skipped")


if __name__ == "__main__":
    main()
