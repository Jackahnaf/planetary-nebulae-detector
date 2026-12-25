"""
Detection metrics, built around false positives per square degree (FP/deg^2).  Pure numpy.

Vocabulary
----------
result  : dict for one image  {gt_boxes (n,4), gt_labels (n,), boxes (m,4), scores (m,), labels (m,)}
          labels: 1 = PN, 2 = mimic.
record  : the metadata dict from pndet_common.load_records (same order as results).

Matching (per image, per class, detections in descending score order, one-to-one):
  TP         the detection overlaps an unmatched ground-truth box of the SAME class
  duplicate  it overlaps a same-class box that is already matched
  on_other   it overlaps only a box of the OTHER class (e.g. a PN call on a known mimic)
  background it overlaps nothing labelled
"Overlap" means IoU >= match_iou (and optionally: detection centre inside the box).

A "false PN candidate" is any PN-class detection above the threshold that is not a TP,
whatever the reason. FP/deg^2 divides that count by the real sky area of the frames
(overlap of repeat crops removed), never by the number of images.
"""
import numpy as np

from pndet_common import group_areas

PN, MIMIC = 1, 2


# ------------------------------------------------------------------ geometry
def iou_matrix(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix0 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy0 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix1 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-12)


def center_inside(det, gt):
    det = np.asarray(det, dtype=np.float64).reshape(-1, 4)
    gt = np.asarray(gt, dtype=np.float64).reshape(-1, 4)
    if len(det) == 0 or len(gt) == 0:
        return np.zeros((len(det), len(gt)), dtype=bool)
    cx = (det[:, 0] + det[:, 2])[:, None] / 2
    cy = (det[:, 1] + det[:, 3])[:, None] / 2
    return (cx >= gt[None, :, 0]) & (cx <= gt[None, :, 2]) & (cy >= gt[None, :, 1]) & (cy <= gt[None, :, 3])


def nms(boxes, scores, thr):
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-scores, kind="stable")
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        ious = iou_matrix(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= thr]
    return np.array(keep, dtype=int)


def class_agnostic_nms(res, iou_thr):
    """One object -> one label: among overlapping detections of any class keep the best scorer."""
    if iou_thr is None or len(res["scores"]) == 0:
        return res
    keep = nms(res["boxes"], res["scores"], iou_thr)
    out = dict(res)
    out["boxes"], out["scores"], out["labels"] = res["boxes"][keep], res["scores"][keep], res["labels"][keep]
    return out


# ------------------------------------------------------------------ matching
def _overlap(det_boxes, gt_boxes, iou_thr, center):
    iou = iou_matrix(det_boxes, gt_boxes)
    ov = iou >= iou_thr
    if center:
        ov = ov | center_inside(det_boxes, gt_boxes)
    return iou, ov


def flag_detections(results, iou_thr, center=False):
    """
    Flag every detection once (valid for any score threshold, because higher-scoring
    detections are always matched first) and record, for every ground-truth box, the
    score it was detected with.
    Returns dict of flat numpy arrays:
      det_img, det_label, det_score, det_tp, det_dup, det_other
      gt_img, gt_label, gt_same (score of the TP detection, -1 if none),
      gt_cross (best score of an other-class detection overlapping it, -1 if none)
    """
    D = {k: [] for k in ("img", "label", "score", "tp", "dup", "other")}
    G = {k: [] for k in ("img", "label", "same", "cross")}
    for i, r in enumerate(results):
        gb, gl = np.asarray(r["gt_boxes"]).reshape(-1, 4), np.asarray(r["gt_labels"]).astype(int)
        db, ds, dl = np.asarray(r["boxes"]).reshape(-1, 4), np.asarray(r["scores"]), np.asarray(r["labels"]).astype(int)
        iou, ov = _overlap(db, gb, iou_thr, center)
        order = np.argsort(-ds, kind="stable")
        tp = np.zeros(len(ds), bool)
        dup = np.zeros(len(ds), bool)
        other = np.zeros(len(ds), bool)
        matched = np.zeros(len(gl), bool)
        gt_same = np.full(len(gl), -1.0)
        gt_cross = np.full(len(gl), -1.0)
        for d in order:
            same = np.where((gl == dl[d]) & ov[d])[0] if len(gl) else np.array([], int)
            if same.size:
                free = same[~matched[same]]
                if free.size:
                    j = free[np.argmax(iou[d, free])]
                    matched[j] = True
                    tp[d] = True
                    gt_same[j] = ds[d]
                else:
                    dup[d] = True
            elif len(gl) and np.any((gl != dl[d]) & ov[d]):
                other[d] = True
            # cross-class evidence for confusion matrices
            if len(gl):
                for j in np.where((gl != dl[d]) & ov[d])[0]:
                    gt_cross[j] = max(gt_cross[j], ds[d])
        D["img"].append(np.full(len(ds), i)); D["label"].append(dl); D["score"].append(ds)
        D["tp"].append(tp); D["dup"].append(dup); D["other"].append(other)
        G["img"].append(np.full(len(gl), i)); G["label"].append(gl)
        G["same"].append(gt_same); G["cross"].append(gt_cross)
    cat = lambda xs, dt: (np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt))
    return dict(
        det_img=cat(D["img"], int), det_label=cat(D["label"], int), det_score=cat(D["score"], float),
        det_tp=cat(D["tp"], bool), det_dup=cat(D["dup"], bool), det_other=cat(D["other"], bool),
        gt_img=cat(G["img"], int), gt_label=cat(G["label"], int),
        gt_same=cat(G["same"], float), gt_cross=cat(G["cross"], float), n_images=len(results))


# ------------------------------------------------------------------ AP / PR
def average_precision(scores, tp, n_gt):
    """All-point interpolated AP and the PR curve (recall, precision, score)."""
    if n_gt == 0:
        return float("nan"), np.zeros(0), np.zeros(0), np.zeros(0)
    order = np.argsort(-scores, kind="stable")
    tp = tp[order].astype(float)
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-12)
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    for k in range(len(mpre) - 2, -1, -1):
        mpre[k] = max(mpre[k], mpre[k + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return ap, recall, precision, scores[order]


def class_ap(results, label, iou_thr, center=False):
    f = flag_detections(results, iou_thr, center)
    m = f["det_label"] == label
    n_gt = int(np.sum(f["gt_label"] == label))
    return average_precision(f["det_score"][m], f["det_tp"][m], n_gt)


# ------------------------------------------------------------------ subsets & areas
def subset_masks(records, cfg):
    e = cfg["eval"]
    kind = np.array([r["kind"] for r in records])
    absb = np.array([abs(r["b"]) for r in records])
    fov = np.array([r["fov"] for r in records])
    std = fov <= e["standard_fov_max_arcsec"]
    neg = kind == "background"
    plane = absb < e["plane_b_deg"]
    return {
        "all": np.ones(len(records), bool),
        # Headline subsets: clean sky at the SAME pixel scale as the training frames. Very large frames
        # (low resolution, a few huge fields dominate the summed area) would otherwise dilute the rate.
        "negatives_standard": neg & std,
        "negatives_plane_standard": neg & plane & std,
        "negatives": neg,
        "negatives_plane": neg & plane,
        "all_standard_scale": std,
        "in_plane": plane,
    }


def mask_area(records, mask):
    return float(sum(group_areas([r for r, m in zip(records, mask) if m]).values()))


# ------------------------------------------------------------------ threshold sweep
def counts_at(flags, mask, label, t):
    """TP / FN / FP (with causes) for one class at threshold t, restricted to images in mask."""
    dm = mask[flags["det_img"]] & (flags["det_label"] == label) & (flags["det_score"] >= t)
    gm = mask[flags["gt_img"]] & (flags["gt_label"] == label)
    n_gt = int(gm.sum())
    tp = int(np.sum(flags["gt_same"][gm] >= t))
    n_det = int(dm.sum())
    fp = n_det - int(np.sum(flags["det_tp"][dm]))
    return dict(n_gt=n_gt, tp=tp, fn=n_gt - tp, fp=fp,
                fp_duplicate=int(np.sum(flags["det_dup"][dm])),
                fp_on_other_class=int(np.sum(flags["det_other"][dm])),
                fp_background=int(np.sum(~flags["det_tp"][dm] & ~flags["det_dup"][dm] & ~flags["det_other"][dm])))


def sweep(flags, records, mask, thresholds, label=PN):
    area = mask_area(records, mask)
    n_img = int(mask.sum())
    rows = []
    for t in thresholds:
        c = counts_at(flags, mask, label, t)
        prec = c["tp"] / (c["tp"] + c["fp"]) if (c["tp"] + c["fp"]) else float("nan")
        rec = c["tp"] / c["n_gt"] if c["n_gt"] else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if (prec == prec and rec == rec and prec + rec > 0) else 0.0
        rows.append(dict(threshold=float(t), area_deg2=area, n_images=n_img, precision=prec, recall=rec, f1=f1,
                         fp_per_deg2=c["fp"] / area if area > 0 else float("nan"),
                         fp_per_image=c["fp"] / n_img if n_img else float("nan"), **c))
    return rows


def choose_threshold(rows, mode="fp_budget", budget=5.0):
    """fp_budget: the lowest threshold (=highest recall) whose FP/deg^2 stays within the budget.
    f1: the threshold with the best F1. Rows must come from a sweep over increasing thresholds."""
    ok = [r for r in rows if r["recall"] == r["recall"]]
    if mode == "f1":
        return max(ok, key=lambda r: (r["f1"], r["threshold"]))["threshold"]
    within = [r for r in ok if r["fp_per_deg2"] <= budget]
    if not within:
        return max(r["threshold"] for r in ok)      # even the strictest threshold exceeds the budget
    return max(within, key=lambda r: (r["recall"], -r["threshold"]))["threshold"]


def recall_at_fp_budget(rows, budget):
    within = [r for r in rows if r["recall"] == r["recall"] and r["fp_per_deg2"] <= budget]
    return max((r["recall"] for r in within), default=0.0)


# ------------------------------------------------------------------ confusion & breakdowns
def confusion(flags, mask, t):
    """Rows 'pn','mimic' = ground-truth objects; columns = what the model called them
    ('pn','mimic','none'). Row 'background' counts false detections on unlabelled sky
    (columns pn/mimic only)."""
    gm = mask[flags["gt_img"]]
    M = np.zeros((3, 3), int)
    for lab, row in ((PN, 0), (MIMIC, 1)):
        sel = gm & (flags["gt_label"] == lab)
        same, cross = flags["gt_same"][sel], flags["gt_cross"][sel]
        none = (same < t) & (cross < t)
        same_wins = (same >= t) & (same >= cross)
        M[row, row] = int(same_wins.sum())
        M[row, 1 - row] = int(((cross >= t) & ~same_wins).sum())
        M[row, 2] = int(none.sum())
    dm = mask[flags["det_img"]] & (flags["det_score"] >= t) & ~flags["det_tp"] & ~flags["det_dup"] & ~flags["det_other"]
    M[2, 0] = int((dm & (flags["det_label"] == PN)).sum())
    M[2, 1] = int((dm & (flags["det_label"] == MIMIC)).sum())
    return M


def per_gt_table(flags, records, t):
    """One row per ground-truth object with how the model treated it at threshold t."""
    rows = []
    for k in range(len(flags["gt_img"])):
        r = records[flags["gt_img"][k]]
        s, c = flags["gt_same"][k], flags["gt_cross"][k]
        lab = flags["gt_label"][k]
        called_pn = (s >= t and lab == PN and s >= c) or (c >= t and lab == MIMIC and c > s)
        called_mimic = (s >= t and lab == MIMIC and s >= c) or (c >= t and lab == PN and c > s)
        rows.append(dict(file=r["file"], kind=r["kind"], subtype=r["subtype"], source=r["source"],
                         abs_b=abs(r["b"]), fov=r["fov"], diam=r["diam"], snr=r.get("snr"),
                         called_pn=bool(called_pn), called_mimic=bool(called_mimic),
                         detected=bool(max(s, c) >= t)))
    return rows


def breakdown(rows, key):
    """Group per-GT rows by key(row) -> list of dicts with n, rate of PN calls, rate of mimic calls, missed."""
    groups = {}
    for r in rows:
        groups.setdefault(key(r), []).append(r)
    out = []
    for k, rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        n = len(rs)
        out.append(dict(group=k, n=n,
                        called_pn=sum(x["called_pn"] for x in rs) / n,
                        called_mimic=sum(x["called_mimic"] for x in rs) / n,
                        missed=sum(not x["detected"] for x in rs) / n))
    return out


# ------------------------------------------------------------------ bootstrap
def bootstrap_ci(flags, records, mask, t, n_boot=500, seed=0, label=PN):
    """95% intervals for recall / precision / FP per deg^2 by resampling object groups
    (so the two crops of an object, and its frame area, stay together)."""
    g_of_img = np.array([r["group"] for r in records])
    groups = sorted(set(g_of_img[mask]))
    garea = group_areas([r for r, m in zip(records, mask) if m])
    stat = {g: [0, 0, 0] for g in groups}          # tp, n_gt, fp
    gm = mask[flags["gt_img"]] & (flags["gt_label"] == label)
    for img, same in zip(flags["gt_img"][gm], flags["gt_same"][gm]):
        g = g_of_img[img]
        stat[g][1] += 1
        stat[g][0] += int(same >= t)
    dm = mask[flags["det_img"]] & (flags["det_label"] == label) & (flags["det_score"] >= t) & ~flags["det_tp"]
    for img in flags["det_img"][dm]:
        stat[g_of_img[img]][2] += 1
    arr = np.array([stat[g] for g in groups], float)
    area = np.array([garea[g] for g in groups], float)
    rng = np.random.default_rng(seed)
    rec, prec, fpd = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(groups), len(groups))
        tp, n_gt, fp = arr[idx].sum(0)
        a = area[idx].sum()
        rec.append(tp / n_gt if n_gt else np.nan)
        prec.append(tp / (tp + fp) if tp + fp else np.nan)
        fpd.append(fp / a if a else np.nan)
    ci = lambda x: [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]
    return dict(recall=ci(rec), precision=ci(prec), fp_per_deg2=ci(fpd))


# ------------------------------------------------------------------ everything at once
def pick_headline(e, available):
    """Which sky the FP/deg^2 budget is applied to: eval.headline_subset if present and non-empty,
    otherwise the first available of the standard-scale negatives, all negatives, everything."""
    want = e.get("headline_subset")
    for name in ([want] if want else []) + ["negatives_standard", "negatives", "all"]:
        if name in available:
            return name
    return "all"


def thresholds_from_cfg(cfg):
    e = cfg["eval"]
    return np.round(np.arange(e["threshold_min"], e["threshold_max"] + 1e-9, e["threshold_step"]), 4)


def prepare_results(results, cfg):
    """Apply class-agnostic NMS (one label per object) before any scoring."""
    return [class_agnostic_nms(r, cfg["eval"]["class_agnostic_nms_iou"]) for r in results]


def evaluate_all(results, records, cfg, threshold=None):
    """Full evaluation. If threshold is None it is chosen here (on THESE data, so only do that on
    validation data); otherwise the given operating point is applied."""
    e = cfg["eval"]
    results = prepare_results(results, cfg)
    flags = flag_detections(results, e["match_iou"], e["match_center"])
    ths = thresholds_from_cfg(cfg)
    masks = subset_masks(records, cfg)
    out = {"n_images": len(records), "sweeps": {}, "ap": {}, "pr_curves": {}}

    out["sweeps"]["pn"] = {name: sweep(flags, records, m, ths, PN) for name, m in masks.items() if m.any()}
    out["sweeps"]["mimic"] = {"all": sweep(flags, records, masks["all"], ths, MIMIC)}

    # AP / mAP at several IoUs (PN and mimic classes), PR curve at the matching IoU
    for iou in e["ap_ious"]:
        aps = {}
        for lab, name in ((PN, "pn"), (MIMIC, "mimic")):
            ap, rec, prec, sc = class_ap(results, lab, iou, e["match_center"])
            aps[name] = ap
            if abs(iou - e["match_iou"]) < 1e-9:
                out["pr_curves"][name] = dict(recall=rec.tolist(), precision=prec.tolist(), score=sc.tolist())
        vals = [v for v in aps.values() if v == v]
        aps["mAP"] = float(np.mean(vals)) if vals else float("nan")
        out["ap"][f"iou_{iou}"] = aps

    # operating point (headline sweep = negatives if present, else everything)
    head_name = pick_headline(e, out["sweeps"]["pn"])
    out["headline_subset"] = head_name
    chosen = threshold
    out["threshold_chosen_on_these_data"] = threshold is None
    # Selection table: recall / F1 are measured on ALL images (that is where the PNe are);
    # FP per deg^2 is measured on the headline subset (clean sky, no labelled objects to confuse it).
    sel = [dict(threshold=a["threshold"], recall=a["recall"], f1=a["f1"], fp_per_deg2=h["fp_per_deg2"])
           for a, h in zip(out["sweeps"]["pn"]["all"], out["sweeps"]["pn"][head_name])]
    if chosen is None:
        chosen = choose_threshold(sel, e["threshold_mode"], e["fp_budget_per_deg2"])
    out["threshold"] = float(chosen)
    out["at_threshold"] = {name: sweep(flags, records, m, [chosen], PN)[0]
                           for name, m in masks.items() if m.any()}
    out["at_threshold_mimic"] = sweep(flags, records, masks["all"], [chosen], MIMIC)[0]
    out["confusion"] = confusion(flags, masks["all"], chosen).tolist()
    out["recall_at_fp_budget"] = recall_at_fp_budget(sel, e["fp_budget_per_deg2"])

    rows = per_gt_table(flags, records, chosen)
    out["by_subtype"] = breakdown(rows, lambda r: r["subtype"])
    out["by_source"] = breakdown([r for r in rows if r["kind"] == "pn"], lambda r: r["source"])
    out["pn_by_plane"] = breakdown([r for r in rows if r["kind"] == "pn"],
                                   lambda r: "plane" if r["abs_b"] < e["plane_b_deg"] else "high_lat")
    out["mimic_by_plane"] = breakdown([r for r in rows if r["kind"] == "mimic"],
                                      lambda r: "plane" if r["abs_b"] < e["plane_b_deg"] else "high_lat")
    def dbin(r):
        d = r["diam"]
        if d is None:
            return "unknown"
        return "<20\"" if d < 20 else "20-50\"" if d < 50 else "50-100\"" if d < 100 else ">100\""
    out["pn_by_diameter"] = breakdown([r for r in rows if r["kind"] == "pn"], dbin)
    def sbin(r):
        v = r["snr"]
        if v is None:
            return "unknown"
        return "a: snr<1 (not visible)" if v < 1 else "b: 1-2" if v < 2 else "c: 2-4" if v < 4 else "d: 4-8" if v < 8 else "e: >=8"
    out["pn_by_snr"] = breakdown([r for r in rows if r["kind"] == "pn"], sbin)
    out["bootstrap"] = {name: bootstrap_ci(flags, records, masks[name], chosen, e["bootstrap"], 0)
                        for name in ("all", "negatives_standard", "negatives", "all_standard_scale") if masks[name].any()}
    return out, flags, results


def quick_metrics(results, records, cfg):
    """Light-weight validation numbers used for model selection during training."""
    e = cfg["eval"]
    results = prepare_results(results, cfg)
    flags = flag_detections(results, e["match_iou"], e["match_center"])
    ths = thresholds_from_cfg(cfg)
    masks = subset_masks(records, cfg)
    out = {}
    for lab, name in ((PN, "pn"), (MIMIC, "mimic")):
        m = flags["det_label"] == lab
        out[f"{name}_ap"] = average_precision(flags["det_score"][m], flags["det_tp"][m],
                                              int(np.sum(flags["gt_label"] == lab)))[0]
    head = pick_headline(e, {n: m for n, m in masks.items() if m.any()})
    allrows = sweep(flags, records, masks["all"], ths, PN)
    headrows = sweep(flags, records, masks[head], ths, PN)
    sel = [dict(threshold=a["threshold"], recall=a["recall"], f1=a["f1"], fp_per_deg2=h["fp_per_deg2"])
           for a, h in zip(allrows, headrows)]
    out["recall_at_fp_budget"] = recall_at_fp_budget(sel, e["fp_budget_per_deg2"])
    out["threshold"] = choose_threshold(sel, e["threshold_mode"], e["fp_budget_per_deg2"])
    return out
