
#!/usr/bin/env python3
"""
Train Faster R-CNN (ResNet-50 FPN v2) on the PN / mimic / background data.

    python train.py --fold 0                 # one cross-validation fold
    python train.py --fold full              # final model on ALL non-test data (fixed epochs)
    python train.py --fold 0 --resume        # continue from runs/<experiment>/fold0/last.pt
    python train.py --fold 0 --smoke         # 2-epoch dry run on ~20 images (checks the whole pipeline)
    python train.py --fold 0 --set train.lr=0.002 --set train.batch_size=4

Per epoch it trains, measures validation loss and detection quality (PN AP, mimic AP, recall at the
FP/deg^2 budget), keeps the best checkpoint (best.pt), writes history.csv, and stops early when
the selected metric has not improved for `train.patience` epochs.  The locked test set is never touched here.
"""
import argparse
import csv
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import yaml

import pndet_metrics as M
import pndet_torch as T
from pndet_common import load_config, load_records, set_seed


def select_records(records, splits, fold):
    by = {r["file"]: r for r in records}

    def get(names, what):
        missing = [x for x in names if x not in by]
        if missing:
            raise SystemExit(f"{len(missing)} {what} images in the splits file are not in the dataset "
                             f"(e.g. {missing[:3]}). Dropped frames? Use the splits file made for this dataset "
                             f"(make_det_splits_v2.py -> splits_ha_v2_clean.json).")
        return [by[x] for x in names]
    if fold == "full":
        return get(splits["dev"], "dev"), None
    f = splits["folds"][int(fold)]
    return get(f["train"], "training"), get(f["val"], "validation")


def make_scheduler(optimizer, total_iters, warmup_iters, floor=0.01):
    def lr_lambda(it):
        if it < warmup_iters:
            return 0.001 + (1 - 0.001) * it / max(1, warmup_iters)
        p = (it - warmup_iters) / max(1, total_iters - warmup_iters)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def make_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def smoke_subset(records, n):
    out = []
    for kind in ("pn", "mimic", "background"):
        out += [r for r in records if r["kind"] == kind][:n]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--fold", required=True, help="0..n_folds-1, or 'full'")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=None, help="override (used by --fold full)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    if args.smoke:
        cfg["train"].update(epochs=2, batch_size=2, num_workers=0, patience=99)
        cfg["model"].update(min_size=320, max_size=320)
        cfg["eval"]["bootstrap"] = 5
    set_seed(cfg["seed"])
    device = T.get_device(args.device)
    use_amp = bool(cfg["train"]["amp"]) and device.type == "cuda"

    records = load_records(cfg)
    with open(cfg["paths"]["splits"]) as f:
        splits = json.load(f)
    train_recs, val_recs = select_records(records, splits, args.fold)
    if args.smoke:
        train_recs = smoke_subset(train_recs, 6)
        val_recs = smoke_subset(val_recs, 3) if val_recs else None
    print(f"fold {args.fold}: {len(train_recs)} train images"
          + (f", {len(val_recs)} validation images" if val_recs else " (no validation: final model)"))

    run_dir = Path(cfg["paths"]["runs_dir"]) / cfg["experiment"] / (f"fold{args.fold}" if args.fold != "full" else "full")
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config_used.yaml", "w") as f:
        yaml.safe_dump(cfg, f)

    epochs = args.epochs or cfg["train"]["epochs"]
    if args.fold == "full" and args.epochs is None:
        best_epochs = []
        for k in range(cfg["splits"]["n_folds"]):
            bp = run_dir.parent / f"fold{k}" / "best.json"
            if bp.exists():
                best_epochs.append(json.load(open(bp))["epoch"] + 1)
        if best_epochs:
            epochs = int(round(float(np.median(best_epochs))))
            print(f"final model: training {epochs} epochs (median best epoch of the CV folds: {best_epochs})")
        else:
            print(f"WARNING: no CV results found; final model uses train.epochs={epochs}")

    model = T.build_model(cfg).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    tc = cfg["train"]
    optimizer = torch.optim.SGD(params, lr=tc["lr"], momentum=tc["momentum"], weight_decay=tc["weight_decay"])
    loader = T.make_train_loader(train_recs, cfg, cfg["seed"])
    iters_per_epoch = len(loader)
    scheduler = make_scheduler(optimizer, epochs * iters_per_epoch, int(tc["warmup_epochs"] * iters_per_epoch))
    scaler = make_scaler(use_amp)

    start_epoch, best, bad = 0, -float("inf"), 0
    last = run_dir / "last.pt"
    if args.resume and last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        if ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        start_epoch, best, bad = ck["epoch"] + 1, ck["best"], ck["bad_epochs"]
        loader.sampler.generator.manual_seed(cfg["seed"] + start_epoch)
        print(f"resumed from {last} at epoch {start_epoch}")
    elif args.resume:
        print("no checkpoint to resume from; starting fresh")

    hist_path = run_dir / "history.csv"
    comps = ["loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg"]
    fields = ["epoch", "lr", "train_loss"] + comps + ["val_loss", "pn_ap", "mimic_ap", "recall_at_fp_budget",
                                                          "threshold", "select_score", "seconds"]
    if not hist_path.exists() or not args.resume:
        with open(hist_path, "w", newline="") as f:
            csv.writer(f).writerow(fields)

    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        T.set_train_mode(model)
        sums, n = {k: 0.0 for k in comps}, 0
        total = 0.0
        for images, targets in loader:
            images = [im.to(device, non_blocking=True) for im in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with torch.autocast(device_type=device.type, enabled=use_amp):
                losses = model(images, targets)
                loss = sum(losses.values())
            if not torch.isfinite(loss):
                parts = {k: float(v) for k, v in losses.items()}
                raise RuntimeError(f"non-finite loss at epoch {epoch}: {parts}; try a lower train.lr")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if tc["grad_clip"]:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, tc["grad_clip"])

            prev_scale = scaler.get_scale() if use_amp else None
            scaler.step(optimizer)
            scaler.update()

            if not use_amp or scaler.get_scale() >= prev_scale:
                scheduler.step()

            total += float(loss)
            for k in comps:
                sums[k] += float(losses.get(k, 0.0))
            n += 1
        row = dict(epoch=epoch, lr=optimizer.param_groups[0]["lr"], train_loss=total / max(n, 1),
                   **{k: sums[k] / max(n, 1) for k in comps})

        score = None
        if val_recs is not None and (epoch + 1) % tc["eval_every"] == 0:
            row["val_loss"] = T.validation_loss(model, val_recs, cfg, device)
            results = T.predict(model, val_recs, cfg, device)
            q = M.quick_metrics(results, val_recs, cfg)
            row.update(pn_ap=q["pn_ap"], mimic_ap=q["mimic_ap"], recall_at_fp_budget=q["recall_at_fp_budget"],
                       threshold=q["threshold"])
            metric = tc["select_metric"]
            score = -row["val_loss"] if metric == "val_loss" else q[metric]
            score = -float("inf") if score != score else score
            row["select_score"] = score
        row["seconds"] = time.time() - t0
        with open(hist_path, "a", newline="") as f:
            csv.writer(f).writerow([row.get(k, "") for k in fields])
        print("  ".join(f"{k}={row[k]:.4f}" if isinstance(row.get(k), float) else f"{k}={row.get(k)}"
                        for k in ("epoch", "train_loss", "val_loss", "pn_ap", "mimic_ap", "recall_at_fp_budget",
                                  "seconds") if k in row), flush=True)

        improved = score is not None and score > best
        if improved:
            best, bad = score, 0
            T.save_checkpoint(run_dir / "best.pt", model, None, None, None, epoch, best, bad, cfg)
            json.dump(dict(epoch=epoch, score=best, **{k: row.get(k) for k in ("pn_ap", "mimic_ap", "recall_at_fp_budget", "val_loss")}),
                      open(run_dir / "best.json", "w"))
        elif score is not None:
            bad += 1
        T.save_checkpoint(last, model, optimizer, scheduler, scaler, epoch, best, bad, cfg)
        if val_recs is not None and bad >= tc["patience"]:
            print(f"early stopping: no improvement for {bad} epochs")
            break

    if val_recs is None:                      # final model: keep the last epoch as "best"
        shutil.copy(last, run_dir / "best.pt")
    json.dump(dict(finished=time.strftime("%Y-%m-%d %H:%M:%S"), experiment=cfg["experiment"],
                   splits=cfg["paths"]["splits"], n_train=len(train_recs), n_val=len(val_recs or [])),
              open(run_dir / "done.json", "w"))
    print(f"done. checkpoints in {run_dir}")


if __name__ == "__main__":
    main()
