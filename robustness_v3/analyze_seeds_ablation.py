#!/usr/bin/env python3
"""
Seeds and band ablation, from EXISTING cross-validation predictions (no GPU, no test set).

    python analyze_seeds_ablation.py --roots runs_bench/bench_v2_clean runs_bench/bench_v3_seeds --out runs_bench/bench_v3_seeds/report_seeds

Variants: main = Ha only, ha_r = Ha + r, ha_i = Ha + i, rgb = Ha + r + i. Seed 0 of main/rgb comes from bench_v2_clean, everything else
from bench_v3_seeds. Writes <out>_seeds.txt/.csv, <out>_ablation.txt/.csv and <out>_ablation.png.

Seed table, per (variant, architecture): AUC of the pooled CV predictions for each seed, mean and SD over seeds, AUC of the seed
ENSEMBLE (mean probability over seeds), and the SD over seeds of the fold AUCs. The CV folds are fixed, so the seed SD measures
training randomness only (initialisation of the head, inner early-stopping split, batch order, augmentation), not data sampling.

Ablation table: seed-mean AUC per variant, and paired differences with 95 % intervals from resampling whole objects (all frames of
an object together; each bootstrap draw recomputes every seed's AUC and averages them, so seed noise and sample noise both enter).
Only seeds present for every variant being compared are used.
"""
import argparse
import itertools

import numpy as np
import pandas as pd

import v3_common as C


def pooled(d):
    return {k: C.auc(g["y"], g["p_pn"]) for k, g in d.groupby(["variant", "arch", "seed"])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--out", default="report_seeds")
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    d = C.load_predictions(a.roots, "cv")
    txt = []
    P = txt.append

    # ------------------------------------------------------------------ 1. seed table
    rows = []
    for (v, arch), g in d.groupby(["variant", "arch"]):
        seeds = sorted(g["seed"].unique())
        aucs = [C.auc(g[g.seed == s]["y"], g[g.seed == s]["p_pn"]) for s in seeds]
        # a seed only counts if it covers every image of the CV set (a half-finished seed would bias the mean)
        full = max(len(g[g.seed == s]) for s in seeds)
        ok = [s for s in seeds if len(g[g.seed == s]) == full]
        ens = g[g.seed.isin(ok)].groupby("file").agg(y=("y", "first"), p=("p_pn", "mean"))
        per_fold_sd = []
        for f in sorted(g.fold.unique()):
            fa = [C.auc(g[(g.seed == s) & (g.fold == f)]["y"], g[(g.seed == s) & (g.fold == f)]["p_pn"]) for s in ok]
            if len(fa) > 1:
                per_fold_sd.append(np.std(fa, ddof=1))
        okA = [x for s, x in zip(seeds, aucs) if s in ok]
        rows.append(dict(variant=v, arch=arch, n_seeds=len(ok), n_images=full, auc_mean=np.mean(okA),
                         auc_sd=np.std(okA, ddof=1) if len(okA) > 1 else np.nan, auc_min=min(okA), auc_max=max(okA),
                         ensemble_auc=C.auc(ens["y"], ens["p"]) if len(ok) > 1 else np.nan,
                         fold_auc_sd_over_seeds=np.mean(per_fold_sd) if per_fold_sd else np.nan,
                         seeds_dropped=sorted(set(seeds) - set(ok))))
    st = pd.DataFrame(rows)
    st["order"] = st["variant"].map({v: i for i, v in enumerate(C.ORDER)})
    st = st.sort_values(["arch", "order"]).drop(columns="order")
    st.to_csv(a.out + "_seeds.csv", index=False)
    P("SEED REPEATS  (pooled 4-fold CV AUC, one value per seed)\n")
    P(f"{'variant':24s} {'arch':14s} {'seeds':>5s} {'AUC mean':>9s} {'SD':>7s} {'min':>7s} {'max':>7s} {'ensemble':>9s} {'fold-AUC SD':>11s}")
    for r in st.itertuples():
        P(f"{C.LABEL[r.variant]:24s} {r.arch:14s} {r.n_seeds:5d} {r.auc_mean:9.4f} {r.auc_sd:7.4f} {r.auc_min:7.4f} {r.auc_max:7.4f} "
          f"{r.ensemble_auc:9.4f} {r.fold_auc_sd_over_seeds:11.4f}")
    P("\nSD = sample SD over seeds of the pooled AUC. fold-AUC SD = SD over seeds of each fold's AUC, averaged over the 4 folds "
      "(the per-fold noise a single-seed fold table carries). ensemble = AUC of the mean probability over seeds.")
    if (st.n_seeds < 3).any():
        P("NOTE: some rows have fewer than 3 seeds; an SD from 2 seeds is only indicative.")

    # ------------------------------------------------------------------ 2. ablation with paired bootstrap
    P("\n\nBAND ABLATION  (seed-mean pooled CV AUC; difference vs Ha only, paired, 95 % object-bootstrap interval)\n")
    abl = []
    variants = [v for v in C.ORDER if v in set(d.variant)]
    rng = np.random.default_rng(a.seed)
    archs = sorted(d.arch.unique())
    tabs = {}
    for arch in archs + ["mean of architectures"]:
        sub_archs = archs if arch == "mean of architectures" else [arch]
        # common images and common seeds across the variants
        data = {}
        for ar in sub_archs:
            da = d[d.arch == ar]
            common_seeds = set.intersection(*[set(da[da.variant == v].seed) for v in variants if (da.variant == v).any()])
            files = set.intersection(*[set(da[da.variant == v].file) for v in variants if (da.variant == v).any()])
            da = da[da.seed.isin(common_seeds) & da.file.isin(files)]
            meta = da.drop_duplicates("file").set_index("file").sort_index()
            mat = {}
            for v in variants:
                x = da[da.variant == v].pivot(index="file", columns="seed", values="p_pn").sort_index()
                mat[v] = x.values
            data[ar] = (meta, mat, sorted(common_seeds))
        if not any(len(v[2]) for v in data.values()):
            continue

        def stat(idx_by_arch):
            out = {v: [] for v in variants}
            for ar in sub_archs:
                meta, mat, _ = data[ar]
                ix = idx_by_arch[ar]
                y = meta["y"].values[ix]
                for v in variants:
                    out[v].append(np.mean([C.auc(y, mat[v][ix, j]) for j in range(mat[v].shape[1])]))
            return {v: float(np.mean(out[v])) for v in variants}

        full = {ar: np.arange(len(data[ar][0])) for ar in sub_archs}
        base = stat(full)
        members = {ar: C.group_index(data[ar][0]["group"].values) for ar in sub_archs}
        boots = []
        for _ in range(a.boot):
            boots.append(stat({ar: C.boot_indices(members[ar], rng) for ar in sub_archs}))
        nseeds = {ar: len(data[ar][2]) for ar in sub_archs}
        P(f"--- {arch}   (seeds used: {sorted(set(nseeds.values()))}, images: {[len(data[ar][0]) for ar in sub_archs]})")
        P(f"{'variant':24s} {'AUC':>7s} {'95% CI':>17s} {'dAUC vs Ha only':>16s} {'95% CI':>17s}")
        for v in variants:
            lo, hi = C.ci([b[v] for b in boots])
            if v == "main":
                dtxt, dci = "ref", ""
            else:
                dd = [b[v] - b["main"] for b in boots]
                l2, h2 = C.ci(dd)
                dtxt, dci = f"{base[v] - base['main']:+.4f}", f"[{l2:+.4f}, {h2:+.4f}]"
                abl.append(dict(arch=arch, variant=v, d_auc=base[v] - base["main"], lo=l2, hi=h2))
            P(f"{C.LABEL[v]:24s} {base[v]:7.4f} [{lo:.4f}, {hi:.4f}] {dtxt:>16s} {dci:>17s}")
        for v1, v2 in (("ha_r", "ha_i"), ("rgb", "ha_r"), ("rgb", "ha_i")):
            if v1 in variants and v2 in variants:
                dd = [b[v1] - b[v2] for b in boots]
                l2, h2 = C.ci(dd)
                P(f"   {C.LABEL[v1]} minus {C.LABEL[v2]}: {base[v1] - base[v2]:+.4f} [{l2:+.4f}, {h2:+.4f}]")
        if "rgb" in variants and base["rgb"] - base["main"] > 0.003:
            for v in ("ha_r", "ha_i"):
                if v in variants:
                    fr = [(b[v] - b["main"]) / (b["rgb"] - b["main"]) for b in boots if abs(b["rgb"] - b["main"]) > 1e-4]
                    l2, h2 = C.ci(fr)
                    P(f"   share of the composite gain recovered by {C.LABEL[v]}: {(base[v] - base['main']) / (base['rgb'] - base['main']):.2f} "
                      f"[{l2:.2f}, {h2:.2f}]   (ratio of two small differences: read with care)")
        P("")
        tabs[arch] = base
    pd.DataFrame(abl).to_csv(a.out + "_ablation.csv", index=False)

    # ------------------------------------------------------------------ 3. by survey (seed-mean AUC, no interval)
    if "survey" in d and d["survey"].notna().any():
        P("AUC BY SURVEY  (seed-mean, pooled over architectures; no interval)\n")
        for sv, g in d.groupby("survey"):
            line = [f"{sv:8s}"]
            for v in variants:
                gg = g[g.variant == v]
                vals = [C.auc(h["y"], h["p_pn"]) for _, h in gg.groupby(["arch", "seed"])]
                line.append(f"{C.LABEL[v]} {np.mean(vals):.4f}" if vals else f"{C.LABEL[v]} -")
            P("  " + "   ".join(line))
    P("\nCaveats: the CV folds are the same for every seed and variant, so these intervals do not include the variation that "
      "a different fold partition would bring; differences below about 0.005 are within what seeds alone produce unless the "
      "interval above excludes zero. The locked test set is not used here.")
    open(a.out + "_seeds.txt", "w").write("\n".join(txt) + "\n")
    print("\n".join(txt))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(archs), figsize=(4 * len(archs), 3.4), sharey=True, squeeze=False)
        for ax, arch in zip(axes[0], archs):
            for i, v in enumerate(variants):
                g = d[(d.arch == arch) & (d.variant == v)]
                vals = [C.auc(h["y"], h["p_pn"]) for _, h in g.groupby("seed")]
                ax.scatter([i] * len(vals), vals, s=18, color="0.55", zorder=2)
                ax.plot([i - 0.25, i + 0.25], [np.mean(vals)] * 2, color="C0", lw=2, zorder=3)
            ax.set_xticks(range(len(variants)))
            ax.set_xticklabels(["Ha", "Ha+r", "Ha+i", "Ha+r+i"][:len(variants)] if variants == C.ORDER else variants)
            ax.set_title(arch)
            ax.grid(alpha=0.3)
        axes[0][0].set_ylabel("pooled CV AUC (dots = seeds)")
        fig.tight_layout()
        fig.savefig(a.out + "_ablation.png", dpi=150)
    except ImportError:
        print("matplotlib not installed: figure skipped")


if __name__ == "__main__":
    main()
