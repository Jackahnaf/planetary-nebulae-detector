"""
Reports for an evaluation: tables, plots, annotated example images.  Torch-free.
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

import pndet_metrics as M

GT_COLOR = {1: (80, 200, 255), 2: (255, 120, 255)}          # PN: cyan, mimic: magenta
TP_COLOR, FP_COLOR = (60, 255, 60), (255, 170, 0)
NAMES = {1: "pn", 2: "mimic"}


def _write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ example images
def render_with_flags(rec, res, flags, thr, out_path):
    im = Image.open(rec["path"]).convert("RGB")
    d = ImageDraw.Draw(im)
    for b, l in zip(res["gt_boxes"], res["gt_labels"]):
        d.rectangle([*map(float, b)], outline=GT_COLOR[int(l)], width=1)
        d.text((float(b[0]) + 2, float(b[3]) + 2), f"GT {NAMES[int(l)]}", fill=GT_COLOR[int(l)])
    for k in range(len(res["scores"])):
        if res["scores"][k] < thr:
            continue
        ok = bool(flags["det_tp"][k])
        col = TP_COLOR if ok else FP_COLOR
        b = [float(x) for x in res["boxes"][k]]
        d.rectangle(b, outline=col, width=2)
        tag = "ok" if ok else ("dup" if flags["det_dup"][k] else "on-other" if flags["det_other"][k] else "FP")
        d.text((b[0] + 2, max(0.0, b[1] - 12)), f"{NAMES[int(res['labels'][k])]} {res['scores'][k]:.2f} {tag}", fill=col)
    d.text((4, 4), f"{rec['kind']}/{rec['subtype']} fov={rec['fov']:.0f}\"", fill=(255, 255, 255))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path)


def write_examples(out_dir, results, records, thr, cfg, n=12, seed=0):
    """Save annotated examples: highest-scoring false PN candidates, missed PNe, and correct detections."""
    rng = np.random.default_rng(seed)
    fp, fn, tp = [], [], []
    for i, (res, rec) in enumerate(zip(results, records)):
        fl = M.flag_detections([res], cfg["eval"]["match_iou"], cfg["eval"]["match_center"])
        s = res["scores"]
        pn_fp = [k for k in range(len(s)) if res["labels"][k] == 1 and s[k] >= thr and not fl["det_tp"][k]]
        if pn_fp:
            fp.append((max(s[k] for k in pn_fp), i, fl))
        pn_gt = [j for j in range(len(res["gt_labels"])) if res["gt_labels"][j] == 1]
        if pn_gt:
            (tp if fl["gt_same"][pn_gt[0]] >= thr else fn).append((0.0, i, fl))
    fp.sort(key=lambda x: -x[0])
    chosen = {"false_positives": fp[:n],
              "missed_pn": [fn[j] for j in rng.permutation(len(fn))[:n]],
              "correct_pn": [tp[j] for j in rng.permutation(len(tp))[:n]]}
    for folder, items in chosen.items():
        for _, i, fl in items:
            render_with_flags(records[i], results[i], fl, thr, Path(out_dir) / "examples" / folder / f"{records[i]['file'].rsplit('.', 1)[0]}.png")
    return {k: len(v) for k, v in chosen.items()}


# ------------------------------------------------------------------ plots
def plot_pr(out, path):
    fig, ax = plt.subplots(figsize=(5, 4))
    for name, c in out["pr_curves"].items():
        if c["recall"]:
            ax.plot(c["recall"], c["precision"], label=f"{name} (AP={out['ap']['iou_' + str(_match_key(out))][name]:.3f})")
    ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.legend(); ax.grid(alpha=0.3); ax.set_title("Precision-recall")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def _match_key(out):
    return out.get("match_iou", 0.1)


def plot_recall_vs_fp(out, path, budget):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    allrows = out["sweeps"]["pn"]["all"]
    for name, rows in out["sweeps"]["pn"].items():
        if name not in ("negatives_standard", "negatives_plane_standard", "negatives", "all_standard_scale"):
            continue
        x = [r["fp_per_deg2"] for r in rows]
        y = [a["recall"] for a in allrows]
        ax.plot(x, y, label=f"FP/deg\u00b2 measured on: {name}")
    ax.axvline(budget, color="gray", ls="--", lw=1)
    ax.set_xscale("symlog", linthresh=0.1); ax.set_xlabel("false PN candidates per square degree")
    ax.set_ylabel("PN recall"); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3); ax.legend(fontsize=7)
    ax.set_title("Recall vs false-positive rate")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_confusion(cm, path, thr):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.8, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3)); ax.set_xticklabels(["called pn", "called mimic", "no detection"], rotation=20)
    ax.set_yticks(range(3)); ax.set_yticklabels(["true pn", "true mimic", "background\n(false detections)"])
    for i in range(3):
        for j in range(3):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title(f"Confusion at threshold {thr:.2f}")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


# ------------------------------------------------------------------ main report
def write_reports(out_dir, out, results, records, flags, cfg, title="", viz=True, n_examples=12):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out["match_iou"] = cfg["eval"]["match_iou"]
    e = cfg["eval"]
    t = out["threshold"]

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(out, f, indent=1, default=float)
    for name, rows in out["sweeps"]["pn"].items():
        _write_csv(out_dir / f"threshold_sweep_pn_{name}.csv", rows)
    for key in ("by_subtype", "by_source", "pn_by_plane", "mimic_by_plane", "pn_by_diameter", "pn_by_snr"):
        _write_csv(out_dir / f"breakdown_{key}.csv", out[key])

    # false PN candidates, with the cause
    fp_rows = []
    for i, (res, rec) in enumerate(zip(results, records)):
        fl = M.flag_detections([res], e["match_iou"], e["match_center"])
        for k in range(len(res["scores"])):
            if res["labels"][k] == 1 and res["scores"][k] >= t and not fl["det_tp"][k]:
                cause = "duplicate" if fl["det_dup"][k] else "on_mimic" if fl["det_other"][k] else "background"
                fp_rows.append(dict(file=rec["file"], image_kind=rec["kind"], subtype=rec["subtype"],
                                    score=float(res["scores"][k]), cause=cause,
                                    box=[round(float(x), 1) for x in res["boxes"][k]]))
    fp_rows.sort(key=lambda r: -r["score"])
    _write_csv(out_dir / "false_pn_candidates.csv", fp_rows)
    (out_dir / "hard_images.txt").write_text("\n".join(sorted({r["file"] for r in fp_rows})) + "\n")

    plot_pr(out, out_dir / "pr_curve.png")
    plot_recall_vs_fp(out, out_dir / "recall_vs_fp.png", e["fp_budget_per_deg2"])
    plot_confusion(out["confusion"], out_dir / "confusion_matrix.png", t)
    shown = write_examples(out_dir, results, records, t, cfg, n=n_examples) if viz else {}
    txt = headline_text(out, cfg, title)
    (out_dir / "summary.txt").write_text(txt)
    return txt, shown


def headline_text(out, cfg, title=""):
    e = cfg["eval"]
    t = out["threshold"]
    L = [f"=== {title} ===", f"images: {out['n_images']}   operating threshold: {t:.2f}"
         + ("  (chosen on these data)" if out["threshold_chosen_on_these_data"] else "  (fixed in advance)")]
    pn = out["at_threshold"]["all"]
    L.append(f"PN  true positives {pn['tp']}  false negatives {pn['fn']}  false positives {pn['fp']}"
             f"   precision {pn['precision']:.3f}  recall {pn['recall']:.3f}  F1 {pn['f1']:.3f}")
    L.append("false PN candidates per square degree (FP/deg^2), by the sky that was counted:")
    for name in ("negatives_standard", "negatives_plane_standard", "negatives", "negatives_plane",
                 "all_standard_scale", "all"):
        if name in out["at_threshold"]:
            r = out["at_threshold"][name]
            ci = out["bootstrap"].get(name, {}).get("fp_per_deg2")
            ci_txt = f"  (95% CI {ci[0]:.2f}-{ci[1]:.2f})" if ci else ""
            star = "  <- headline" if name == out.get("headline_subset") else ""
            L.append(f"   {name:26s} {r['fp_per_deg2']:8.2f}  [{r['fp']} FP, {r['n_images']} frames, "
                     f"{r['area_deg2']:.2f} deg^2, {r['fp_per_image']:.3f} FP per frame]{ci_txt}{star}")
    head = out["at_threshold"].get(out.get("headline_subset"))
    if head and head["area_deg2"] > 0:
        L.append(f"   (resolution: one false positive on the headline sky = {1.0 / head['area_deg2']:.2f} FP/deg^2)")
    L.append(f"   of the false PN candidates on all frames: duplicates {pn['fp_duplicate']}, "
             f"on a known mimic {pn['fp_on_other_class']}, on unlabelled sky {pn['fp_background']}")
    L.append("AP (PN / mimic / mAP) by matching IoU: " + "; ".join(
        f"IoU {k.split('_')[1]}: {v['pn']:.3f} / {v['mimic']:.3f} / {v['mAP']:.3f}" for k, v in out["ap"].items()))
    L.append(f"recall at <= {e['fp_budget_per_deg2']} FP/deg^2: {out['recall_at_fp_budget']:.3f}")
    if out.get("pn_by_snr") and any(r["group"] != "unknown" for r in out["pn_by_snr"]):
        L.append("PN recall by how visible the nebula is (contrast / local noise):")
        for r in out["pn_by_snr"]:
            L.append(f"   {r['group']:24s} n={r['n']:5d}  recall {r['called_pn']:.3f}")
    L.append("mimics called PN, by type (the central question):")
    for r in out["by_subtype"]:
        if r["group"] != "pn":
            L.append(f"   {r['group']:20s} n={r['n']:4d}  called PN {r['called_pn']:.3f}  called mimic {r['called_mimic']:.3f}  missed {r['missed']:.3f}")
    cm = out["confusion"]
    L.append(f"confusion rows [true pn, true mimic, background] x cols [pn, mimic, none]: {cm}")
    return "\n".join(L) + "\n"
