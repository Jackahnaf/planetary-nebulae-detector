#!/usr/bin/env python3
"""
Train + evaluate one PN-vs-mimic classifier (ResNet / ConvNeXt) on one split of the benchmark.

    python train_cls.py --split cv --fold 0 --variant main --set model.arch=convnext_tiny
    python train_cls.py --split survey_to_iphas --fold 0 --variant main --set model.arch=resnet50
    python train_cls.py --split test --variant main --set model.arch=convnext_tiny     # ONCE, at the very end

Splits (from splits_bench.json, see make_bench_splits.py):
    cv               the detector's 4 grouped, stratified folds (fold 0-3)
    survey_to_iphas  train on VPHAS+ (south), test on IPHAS (north)      (fold 0)
    survey_to_vphas  the reverse                                          (fold 0)
    random_leaky     image-level folds that ignore objects / sky (leakage control, fold 0-3)
    test             train on all dev data, test on the locked test set

Early stopping uses an INNER validation set carved from the training part (by sky block + duplicate cluster), so the
held-out fold is never used for any choice and its numbers are unbiased.

Writes  <runs_dir>/<experiment>/<variant>/<split>/fold<k>/
    best.pt, train_log.csv, predictions.csv (one row per held-out image: P(PN), metadata, defect-injection scores),
    embeddings.npz (penultimate features, for the survey / duplicate probes), metrics.json
"""
import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import bench_common as B
import bench_torch as T


def inner_split(records, clusters, frac, seed):
    """Hold out ~frac of the training objects, whole sky blocks and duplicate clusters at a time, stratified."""
    from sklearn.model_selection import StratifiedGroupKFold
    k = max(2, round(1 / frac))
    groups = np.array([f"{clusters.get(r['file'], r['group'])}" for r in records])
    # coarse sky blocks so neighbours stay together
    blocks = []
    for r in records:
        l, b = B.radec_to_lb(r["ra"], r["dec"])
        blocks.append(f"{int(l // 5)}_{int((b + 90) // 5)}")
    # merge cluster and block ids
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for g, bl in zip(groups, blocks):
        a, b2 = find("c" + g), find("b" + bl)
        if a != b2:
            parent[a] = b2
    gid = np.array([find("c" + g) for g in groups])
    strata = np.array([r["label_sub"] for r in records])
    sg = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    tr, va = next(iter(sg.split(np.zeros(len(records)), strata, gid)))
    return [records[i] for i in tr], [records[i] for i in va]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config_bench.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--split", default="cv",
                    help="cv | survey_to_iphas | survey_to_vphas | random_leaky | test, or any other key of the splits file "
                         "(e.g. cv_snrm, eq_train_iphas, eq_train_vphas from make_p23_splits.py)")
    ap.add_argument("--train-key", default="dev",
                    help="only with --split test: which list of the splits file to train on (dev = normal; dev_snrm = S/N-matched)")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed-offset", type=int, default=0,
                    help="repeat a run with another random seed (init of the head, inner split, batch order, augmentation). "
                         "0 = the original seed (cfg seed + fold), so old commands behave the same. Use a different --variant "
                         "name for each offset (e.g. main_s1): the seed is not part of the output folder name.")
    ap.add_argument("--variant", default="main", help="name of this experiment variant (folder name)")
    ap.add_argument("--smoke", action="store_true", help="tiny subset, 2 epochs, no workers")
    ap.add_argument("--device", default=None)
    ap.add_argument("--inner-frac", type=float, default=0.15)
    args = ap.parse_args()

    cfg = B.load_config(args.config, args.set)
    if args.smoke:
        cfg["train"].update(epochs=2, num_workers=0, batch_size=8, patience=5)
    seed = cfg["seed"] + args.fold + 1000 * args.seed_offset
    B.set_seed(seed)
    random.seed(seed)
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    arch = cfg["model"]["arch"]
    out = Path(cfg["paths"]["runs_dir"]) / cfg["experiment"] / f"{args.variant}__{arch}" / args.split / f"fold{args.fold}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"output: {out}   device: {dev}")

    recs = B.load_bench_records(cfg)
    by = {r["file"]: r for r in recs}
    sp = json.load(open(cfg["paths"]["bench_splits"]))
    excl = set(sp.get("exclude", []))
    if args.split == "test":
        if not args.smoke:
            with open(Path(cfg["paths"]["runs_dir"]) / cfg["experiment"] / "test_access.log", "a") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {args.variant} {arch}\n")
        part = {"train": sp[args.train_key], "val": sp["test"]}
    else:
        if args.split not in sp:
            raise SystemExit(f"split '{args.split}' is not in {cfg['paths']['bench_splits']} (keys: "
                             f"{[k for k, v in sp.items() if isinstance(v, list)]}); did you pass --set paths.bench_splits=...?")
        folds = sp[args.split]
        if args.fold >= len(folds):
            raise SystemExit(f"split {args.split} has {len(folds)} fold(s)")
        part = folds[args.fold]
    train_all = [by[f] for f in part["train"] if f in by and f not in excl]
    val = [by[f] for f in part["val"] if f in by and f not in excl]
    if cfg["train"].get("train_filter", "all") == "clean":
        n0 = len(train_all)
        train_all = [r for r in train_all if r["qc_verdict"] == "ok"]
        print(f"train_filter=clean: {len(train_all)} of {n0} training images kept (QC verdict ok)")
        if n0 and not train_all:
            raise SystemExit("no QC-clean training images: are paths.qc_reports set?")
    tr, inner = inner_split(train_all, sp.get("cluster", {}), args.inner_frac, seed)
    if args.smoke:
        rng = random.Random(0)
        tr = rng.sample(tr, min(48, len(tr)))
        inner = rng.sample(inner, min(16, len(inner)))
        val = rng.sample(val, min(24, len(val)))
    classes = B.subtype_classes(recs) if cfg["train"].get("task", "binary") == "subtype" else None
    n_out = len(classes) if classes else 2
    print(f"train {len(tr)}  inner-val {len(inner)}  held-out {len(val)}   classes: {classes or ['mimic', 'pn']}")
    print("  train:", dict(Counter(r['label_sub'] for r in tr)))
    print("  held-out:", dict(Counter(r['label_sub'] for r in val)))

    try:
        model = T.build_model(arch, n_out, cfg["model"].get("pretrained", "imagenet"), cfg["model"].get("drop_rate", 0.2))
    except Exception as e:                                         # no internet on a compute node, etc.
        if not args.smoke:
            raise SystemExit(f"could not build {arch} with pretrained weights ({e}). Run prepare_weights_bench.py "
                             f"on the login node first.")
        print(f"WARNING (smoke): pretrained weights unavailable ({type(e).__name__}); using random init")
        model = T.build_model(arch, n_out, "none")
    model.to(dev)
    t = cfg["train"]
    opt = torch.optim.AdamW(T.param_groups(model, t["lr"], t.get("backbone_lr_mult", 0.1), t["weight_decay"]))
    loader = T.train_loader(tr, cfg, classes, seed)
    steps = t["epochs"] * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, T.cosine_lambda(steps, t.get("warmup_epochs", 1) * len(loader)))
    use_amp = bool(t.get("amp", True)) and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    crit = torch.nn.CrossEntropyLoss(label_smoothing=t.get("label_smoothing", 0.0))

    best, bad, log = -1.0, 0, []
    for ep in range(t["epochs"]):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y, _ in loader:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(dev.type, enabled=use_amp):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(y)
            n += len(y)
        p, _ = T.predict(model, inner, cfg, dev, classes, tta=False)
        y_in = np.array([r["y"] for r in inner])
        a = B.auc(y_in, p)
        score = a if a == a else -float(np.mean((p - y_in) ** 2))
        log.append(dict(epoch=ep + 1, train_loss=tot / max(n, 1), inner_auc=a, seconds=time.time() - t0))
        print(f"epoch {ep + 1:3d}  loss {tot / max(n, 1):.4f}  inner-val AUC {a:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        if score > best:
            best, bad = score, 0
            torch.save(dict(model=model.state_dict(), cfg=cfg, classes=classes, epoch=ep + 1, inner_auc=a), out / "best.pt")
        else:
            bad += 1
            if bad >= t["patience"]:
                print("early stop")
                break
    B.write_csv(out / "train_log.csv", log)

    # ---------------------------------------------------------------- held-out evaluation
    ck = torch.load(out / "best.pt", map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"])
    tta = cfg["eval"].get("tta", True)
    p, pr, feats = T.predict(model, val, cfg, dev, classes, tta=tta, features=True)
    rows = []
    for i, r in enumerate(val):
        row = B.pred_row(r)
        row.update(p_pn=float(p[i]), split=args.split, fold=args.fold, variant=args.variant, arch=arch,
                   channel=cfg["data"]["channel"], mask=cfg["data"]["mask"], train_filter=t.get("train_filter", "all"),
                   task=t.get("task", "binary"))
        if classes:
            for j, c in enumerate(classes):
                row[f"p_{c}"] = float(pr[i, j])
            row["pred_sub"] = classes[int(np.argmax(pr[i]))]
        rows.append(row)
    if cfg["eval"].get("inject_defects", True):
        for kind in B.DEFECT_TYPES:
            pi, _ = T.predict(model, val, cfg, dev, classes, tta=tta, inject=kind)
            for i in range(len(val)):
                rows[i][f"p_pn_inj_{kind}"] = float(pi[i])
    B.write_csv(out / "predictions.csv", rows)
    np.savez_compressed(out / "embeddings.npz", files=np.array([r["file"] for r in val]), feats=feats)
    y = np.array([r["y"] for r in val])
    g = np.array([r["group"] for r in val])
    m = dict(variant=args.variant, arch=arch, split=args.split, fold=args.fold, n=len(val), best_epoch=ck["epoch"],
             inner_auc=ck["inner_auc"], auc=B.auc(y, p), auc_ci=B.group_bootstrap(B.auc, y, p, g, n=200),
             balanced_acc=B.balanced_acc(y, p), pn_recall_at_5pct_mimic_fpr=B.recall_at_fpr(y, p, 0.05))
    json.dump(m, open(out / "metrics.json", "w"), indent=1)
    print(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
