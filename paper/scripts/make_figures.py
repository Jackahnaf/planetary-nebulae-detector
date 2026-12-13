#!/usr/bin/env python3
"""Publication figures for the PN-vs-mimic benchmark paper.

Every number comes from the benchmark report (report/report.md, run bench_v2_clean) or from its tables/
(copied to paper/data/). Values that exist only in report.md are transcribed below, section by section, so that
each can be checked line by line against the report. Nothing is simulated or interpolated.

    python scripts/make_figures.py            # writes figures/*.pdf
    python scripts/make_figures.py --roc DIR  # also redraws the ROC from per-model predictions.csv files, if available

Figure width follows MNRAS: one column = 84 mm (3.31 in), two columns = 174 mm (6.85 in).
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent.parent
DATA, FIG = HERE / "data", HERE / "figures"
COL, DCOL = 3.31, 6.85

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
    "ytick.right": True, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})
# colour-blind-safe palette (Okabe & Ito)
C_HA, C_RGB, C_DET, C_GBM, C_CTRL = "#0072B2", "#D55E00", "#009E73", "#7f7f7f", "#CC79A7"

NICE = {
    "rgb__convnext_tiny": "ConvNeXt-T (H$\\alpha$, $r$, $i$)", "rgb__resnet18": "ResNet-18 (H$\\alpha$, $r$, $i$)",
    "rgb__resnet50": "ResNet-50 (H$\\alpha$, $r$, $i$)", "detector__frcnn": "Faster R-CNN detector",
    "main__convnext_tiny": "ConvNeXt-T (H$\\alpha$)", "main__resnet18": "ResNet-18 (H$\\alpha$)",
    "main__resnet50": "ResNet-50 (H$\\alpha$)", "objonly__convnext_tiny": "ConvNeXt-T, object only",
    "objonly__resnet50": "ResNet-50, object only", "baseline_morphology__gbm": "GBM: morphology indices",
    "bgonly__convnext_tiny": "ConvNeXt-T, background only", "bgonly__resnet50": "ResNet-50, background only",
    "baseline_acquisition__gbm": "GBM: acquisition", "baseline_meta+size__gbm": "GBM: metadata + size",
    "baseline_metadata__gbm": "GBM: metadata", "baseline_size__gbm": "GBM: size",
}

# report.md section 1c (locked test, 1417 images): AUC, lo, hi
TEST = {
    "rgb__convnext_tiny": (0.993, 0.989, 0.996), "rgb__resnet18": (0.990, 0.983, 0.996),
    "rgb__resnet50": (0.984, 0.977, 0.991), "detector__frcnn": (0.981, 0.972, 0.989),
    "main__convnext_tiny": (0.975, 0.963, 0.984), "main__resnet18": (0.974, 0.964, 0.983),
    "main__resnet50": (0.974, 0.964, 0.982), "baseline_morphology__gbm": (0.940, 0.923, 0.956),
    "baseline_acquisition__gbm": (0.856, 0.830, 0.884), "baseline_meta+size__gbm": (0.835, 0.803, 0.867),
    "baseline_metadata__gbm": (0.828, 0.799, 0.860), "baseline_size__gbm": (0.479, 0.440, 0.520),
}

# report.md section 2 (external survey test): (model, direction) -> (ext AUC, lo, hi, CV AUC on that survey)
TRANSFER = {
    ("main__convnext_tiny", "V2I"): (0.974, 0.955, 0.988, 0.987), ("main__convnext_tiny", "I2V"): (0.890, 0.873, 0.905, 0.978),
    ("main__resnet18", "V2I"): (0.978, 0.968, 0.987, 0.984), ("main__resnet18", "I2V"): (0.918, 0.904, 0.931, 0.974),
    ("main__resnet50", "V2I"): (0.961, 0.944, 0.975, 0.980), ("main__resnet50", "I2V"): (0.893, 0.878, 0.909, 0.971),
    ("baseline_morphology__gbm", "V2I"): (0.962, 0.946, 0.976, 0.965), ("baseline_morphology__gbm", "I2V"): (0.924, 0.910, 0.937, 0.955),
    ("baseline_acquisition__gbm", "V2I"): (0.724, 0.680, 0.761, 0.747), ("baseline_acquisition__gbm", "I2V"): (0.605, 0.579, 0.634, 0.774),
    ("baseline_metadata__gbm", "V2I"): (0.585, 0.534, 0.638, 0.663), ("baseline_metadata__gbm", "I2V"): (0.705, 0.676, 0.732, 0.748),
}

# report.md section 6, Grad-CAM enrichment (CAM share / area share), regions in report order
REGIONS = ["artifact", "central", "boundary", "shell", "stars", "diffuse", "background"]
CAM = {
    "main__convnext_tiny": {
        "PN, correct": [0.2, 6.5, 3.2, 4.5, 0.5, 0.6, 0.6], "PN, missed": [1.0, 1.0, 1.0, 1.2, 1.3, 1.2, 1.0],
        "mimic, correct": [0.7, 1.7, 1.6, 1.9, 1.5, 1.3, 0.9], "mimic, called PN": [0.2, 5.0, 3.1, 3.7, 0.7, 0.9, 0.8]},
    "main__resnet18": {
        "PN, correct": [0.2, 4.6, 2.8, 3.4, 0.6, 0.7, 0.8], "PN, missed": [1.2, 0.3, 0.4, 0.4, 1.0, 1.0, 1.0],
        "mimic, correct": [1.0, 0.9, 0.9, 1.0, 1.0, 1.0, 1.0], "mimic, called PN": [0.2, 4.8, 3.1, 3.5, 0.8, 0.8, 0.9]},
    "main__resnet50": {
        "PN, correct": [0.1, 8.4, 3.6, 5.2, 0.3, 0.4, 0.5], "PN, missed": [0.4, 4.1, 2.7, 3.4, 0.8, 0.8, 0.9],
        "mimic, correct": [0.3, 4.5, 2.9, 3.5, 0.8, 0.7, 0.9], "mimic, called PN": [0.2, 7.0, 4.0, 4.9, 0.6, 0.8, 0.8]},
}


def read_csv(name):
    with open(DATA / name) as f:
        return list(csv.DictReader(f))


def fig_leaderboard():
    cv = {r["model"]: (float(r["auc"]), float(r["auc_lo"]), float(r["auc_hi"])) for r in read_csv("leaderboard_cv.csv")}
    order = [m for m in cv if m != "baseline_size__gbm"]          # size baseline (AUC 0.47) shown in the table only
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(DCOL, 3.0), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.05),
                                 sharey=True)
    y = np.arange(len(order))[::-1]
    for ax, lo_x, hi_x in ((a1, 0.74, 1.0), (a2, 0.955, 1.0)):
        for yi, m in zip(y, order):
            c = C_RGB if m.startswith("rgb") else C_HA if m.startswith(("main", "objonly")) else \
                C_DET if m.startswith("detector") else C_CTRL if m.startswith("bgonly") else C_GBM
            a, lo, hi = cv[m]
            ax.errorbar(a, yi + 0.15, xerr=[[a - lo], [hi - a]], fmt="o", ms=3.2, color=c, mfc=c, lw=0.9, capsize=1.5)
            if m in TEST:
                a, lo, hi = TEST[m]
                ax.errorbar(a, yi - 0.15, xerr=[[a - lo], [hi - a]], fmt="s", ms=3.2, color=c, mfc="white",
                            lw=0.9, capsize=1.5)
        ax.set_xlim(lo_x, hi_x)
        ax.grid(axis="x", lw=0.3, alpha=0.5)
        ax.set_xlabel("ROC AUC (PN vs mimic)")
    a1.set_yticks(y)
    a1.set_yticklabels([NICE[m] for m in order])
    a1.set_ylim(-0.7, len(order) - 0.3)
    a2.set_title("zoom, AUC $\\geq$ 0.955", pad=3)
    h1 = a1.errorbar([], [], xerr=[], fmt="o", color="k", ms=3.2, lw=0.9, label="grouped 4-fold CV (3928 images)")
    h2 = a1.errorbar([], [], xerr=[], fmt="s", color="k", mfc="white", ms=3.2, lw=0.9,
                     label="locked test (1417 images)")
    a1.legend(handles=[h1, h2], loc="upper left", frameon=False)
    fig.savefig(FIG / "fig_leaderboard.pdf")
    plt.close(fig)


def fig_transfer():
    models = ["main__convnext_tiny", "main__resnet18", "main__resnet50", "baseline_morphology__gbm",
              "baseline_acquisition__gbm", "baseline_metadata__gbm"]
    lab = ["ConvNeXt-T", "ResNet-18", "ResNet-50", "GBM morph.", "GBM acq.", "GBM meta."]
    fig, axes = plt.subplots(1, 2, figsize=(DCOL, 2.3), sharey=True, gridspec_kw=dict(wspace=0.06))
    x = np.arange(len(models))
    for ax, d, title in ((axes[0], "V2I", "train VPHAS+ $\\rightarrow$ test IPHAS (844 images)"),
                         (axes[1], "I2V", "train IPHAS $\\rightarrow$ test VPHAS+ (2667 images)")):
        cvv = [TRANSFER[(m, d)][3] for m in models]
        ext = np.array([TRANSFER[(m, d)][:3] for m in models])
        ax.plot(x - 0.12, cvv, "o", color="k", mfc="k", ms=3.5, label="grouped CV within test survey")
        ax.errorbar(x + 0.12, ext[:, 0], yerr=[ext[:, 0] - ext[:, 1], ext[:, 2] - ext[:, 0]], fmt="s", ms=3.5,
                    color=C_RGB, mfc="white", lw=0.9, capsize=1.5, label="external (cross-survey) test")
        for xi, c, e in zip(x, cvv, ext[:, 0]):
            ax.plot([xi - 0.12, xi + 0.12], [c, e], color="0.6", lw=0.6, zorder=0)
        ax.set_xticks(x)
        ax.set_xticklabels(lab, rotation=30, ha="right")
        ax.set_title(title, pad=3)
        ax.set_ylim(0.5, 1.0)
        ax.grid(axis="y", lw=0.3, alpha=0.5)
    axes[0].set_ylabel("ROC AUC")
    axes[0].legend(loc="lower left", frameon=False)
    fig.savefig(FIG / "fig_transfer.pdf")
    plt.close(fig)


def fig_mimic():
    rows = read_csv("mimic_types.csv")
    name = {"hash_rejected": "HASH-rejected", "symbiotic_star": "symbiotic star", "post_agb_star": "post-AGB star",
            "reflection_nebula": "reflection nebula", "hii_region": "H\\,{\\sc ii} region",
            "supernova_remnant": "SNR"}
    name["hii_region"] = "H II region"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(DCOL, 2.0), sharey=True, gridspec_kw=dict(wspace=0.06))
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows):
        f, lo, hi = float(r["fp_rate"]), float(r["fp_lo"]), float(r["fp_hi"])
        a1.errorbar(f, yi, xerr=[[f - lo], [hi - f]], fmt="o", color=C_HA, ms=3.5, lw=0.9, capsize=1.5)
        a = float(r["auc_vs_pn"])
        a2.errorbar(a, yi, xerr=[[a - float(r["auc_lo"])], [float(r["auc_hi"]) - a]], fmt="s", color=C_HA,
                    mfc="white", ms=3.5, lw=0.9, capsize=1.5)
    a1.set_yticks(y)
    a1.set_yticklabels([f"{name[r['subtype']]} ({r['called_pn']}/{r['n']})" for r in rows])
    a1.set_xlabel("fraction classified as PN at $P(\\mathrm{PN})\\geq0.5$")
    a2.set_xlabel("ROC AUC, PNe vs this mimic type")
    a1.set_xlim(0, 0.33)
    a2.set_xlim(0.9, 1.0)
    for ax in (a1, a2):
        ax.grid(axis="x", lw=0.3, alpha=0.5)
    fig.savefig(FIG / "fig_mimic_types.pdf")
    plt.close(fig)


def fig_snr():
    rows = read_csv("by_snr.csv")
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(COL, 2.4))
    for key, lo, hi, lab, c, mk in (("pn_recall", "rec_lo", "rec_hi", "PN recall", C_HA, "o"),
                                    ("mimic_fp", "fp_lo", "fp_hi", "mimic false-positive rate", C_RGB, "s"),
                                    ("auc", "auc_lo", "auc_hi", "AUC within quartile", C_DET, "D")):
        v = np.array([float(r[key]) for r in rows])
        e = np.array([[float(r[key]) - float(r[lo]), float(r[hi]) - float(r[key])] for r in rows]).T
        ax.errorbar(x, v, yerr=e, fmt=mk + "-", color=c, ms=3.2, lw=0.9, capsize=1.5, label=lab)
    ax.set_xticks(x)
    def rng(r):
        a, b = r["snr"].split("(")[1].rstrip(")").rsplit("-", 1)
        return f"{a.replace('-', chr(8722))}\u2013{b}"
    ax.set_xticklabels([f"Q{i + 1}\n{rng(r)}\n{r['n_pn']}/{r['n_mimic']}" for i, r in enumerate(rows)])
    ax.set_xlabel("PN H$\\alpha$ S/N quartile: range; $N_\\mathrm{PN}/N_\\mathrm{mimic}$")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", lw=0.3, alpha=0.5)
    ax.legend(loc="center right", frameon=False)
    fig.savefig(FIG / "fig_snr.pdf")
    plt.close(fig)


def fig_cam():
    groups = ["PN, correct", "PN, missed", "mimic, correct", "mimic, called PN"]
    cols = [C_HA, "#56B4E9", C_RGB, "#E69F00"]
    fig, axes = plt.subplots(1, 3, figsize=(DCOL, 2.1), sharey=True, gridspec_kw=dict(wspace=0.05))
    x = np.arange(len(REGIONS))
    w = 0.2
    for ax, m, t in zip(axes, ["main__convnext_tiny", "main__resnet18", "main__resnet50"],
                        ["ConvNeXt-T", "ResNet-18", "ResNet-50"]):
        for k, (g, c) in enumerate(zip(groups, cols)):
            ax.bar(x + (k - 1.5) * w, CAM[m][g], w, color=c, label=g, lw=0)
        ax.axhline(1, color="k", lw=0.6, ls=":")
        ax.set_xticks(x)
        ax.set_xticklabels(REGIONS, rotation=40, ha="right")
        ax.set_title(f"{t} (H$\\alpha$ only)", pad=3)
        ax.grid(axis="y", lw=0.3, alpha=0.5)
    axes[0].set_ylabel("Grad-CAM enrichment\n(attention share / area share)")
    axes[0].legend(loc="upper right", frameon=False, fontsize=6)
    fig.savefig(FIG / "fig_gradcam.pdf")
    plt.close(fig)


def fig_morph():
    rows = read_csv("morphology_pn_vs_hii.csv")
    rows.sort(key=lambda r: abs(float(r["auc"]) - 0.5))
    nice = {"filling": "filling factor", "asymmetry": "point asymmetry", "clumpiness": "clumpiness",
            "edge_sharpness": "edge sharpness", "peak_snr": "peak S/N", "central_peak": "central peak",
            "axis_ratio": "axis ratio (minor/major)", "gini": "Gini coefficient", "concentration": "concentration",
            "outer_emission": "outer diffuse emission", "ring_index": "ring index"}
    fig, ax = plt.subplots(figsize=(COL, 2.6))
    y = np.arange(len(rows))
    for yi, r in zip(y, rows):
        a, lo, hi = float(r["auc"]), float(r["lo"]), float(r["hi"])
        c = C_HA if a > 0.5 else C_RGB
        ax.errorbar(a, yi, xerr=[[a - lo], [hi - a]], fmt="o", color=c, ms=3.2, lw=0.9, capsize=1.5)
    ax.axvline(0.5, color="k", lw=0.6, ls=":")
    ax.set_yticks(y)
    ax.set_yticklabels([nice[r["index"]] for r in rows])
    ax.set_xlim(0, 1)
    ax.set_xlabel("single-index ROC AUC, PN vs H II region")
    ax.text(0.97, 0.3, "higher in PNe", ha="right", color=C_HA, fontsize=6.5)
    ax.text(0.03, len(rows) - 1.0, "lower in PNe", ha="left", color=C_RGB, fontsize=6.5)
    ax.grid(axis="x", lw=0.3, alpha=0.5)
    fig.savefig(FIG / "fig_morphology.pdf")
    plt.close(fig)


def fig_roc(pred_dir):
    """Redraw the pooled CV ROC from per-model predictions.csv files (columns y, p) under pred_dir/<model>/cv/."""
    from sklearn.metrics import roc_curve
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(DCOL, 2.8), gridspec_kw=dict(wspace=0.25))
    for m, c in (("detector__frcnn", C_DET), ("rgb__convnext_tiny", C_RGB), ("main__convnext_tiny", C_HA),
                 ("baseline_morphology__gbm", C_GBM), ("bgonly__convnext_tiny", C_CTRL)):
        ys, ps = [], []
        for f in sorted((Path(pred_dir) / m / "cv").glob("fold*/predictions.csv")):
            for r in csv.DictReader(open(f)):
                ys.append(int(r["y"]))
                ps.append(float(r["p"]))
        if not ys:
            continue
        fpr, tpr, _ = roc_curve(ys, ps)
        for ax in (a1, a2):
            ax.plot(fpr, tpr, color=c, lw=1, label=NICE[m])
    a2.set_xlim(0, 0.1)
    a2.set_ylim(0.7, 1.0)
    for ax in (a1, a2):
        ax.set_xlabel("mimic false-positive rate")
        ax.set_ylabel("PN true-positive rate")
    a1.plot([0, 1], [0, 1], "k:", lw=0.6)
    a1.legend(loc="lower right", frameon=False, fontsize=6)
    fig.savefig(FIG / "fig_roc.pdf")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--roc", default=None, help="runs_bench/bench_v2_clean (to redraw the ROC from predictions)")
    args = ap.parse_args()
    FIG.mkdir(exist_ok=True)
    fig_leaderboard()
    fig_transfer()
    fig_mimic()
    fig_snr()
    fig_cam()
    fig_morph()
    if args.roc:
        fig_roc(args.roc)
    print("figures written to", FIG)
