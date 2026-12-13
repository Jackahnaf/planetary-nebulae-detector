"""
PyTorch side: dataset + augmentation, Faster R-CNN builder, inference, checkpoints.
Everything that needs torch lives here; the metrics / splits stay torch-free.
"""
import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from pndet_common import hflip_boxes, rot90_boxes, vflip_boxes


# ------------------------------------------------------------------ image loading
def load_image_array(path, data_cfg):
    """float32 array (H, W) in [0, 1]. DSS/Legacy JPEGs are 8-bit; colour is optionally discarded."""
    with Image.open(path) as im:
        if data_cfg.get("grayscale", True):
            a = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
            a = np.repeat(a[..., None], 3, axis=2)
        else:
            a = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    if data_cfg.get("stretch", "none") == "percentile":
        lo, hi = np.percentile(a, data_cfg.get("stretch_percentiles", [0.5, 99.5]))
        a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
    return a                                            # (H, W, 3)


class PNDataset(Dataset):
    """One item = (image tensor 3xHxW in [0,1], target dict). Background images get empty targets."""

    def __init__(self, records, cfg, train):
        self.records, self.cfg, self.train = records, cfg, train

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        a = load_image_array(r["path"], self.cfg["data"])
        boxes = r["boxes"].copy()
        labels = r["labels"].copy()
        if self.train:
            a, boxes = self._augment(a, boxes)
        img = torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))
        target = {"boxes": torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                  "labels": torch.as_tensor(labels, dtype=torch.int64),
                  "image_id": torch.tensor([i])}
        return img, target

    def _augment(self, a, boxes):
        g = self.cfg["augment"]
        size = a.shape[0]
        if g.get("rot90", False):
            k = random.randint(0, 3)
            if k:
                a = np.rot90(a, k, axes=(0, 1))
                boxes = rot90_boxes(boxes, k, size)
        if g.get("hflip", False) and random.random() < 0.5:
            a = a[:, ::-1]
            boxes = hflip_boxes(boxes, size)
        if g.get("vflip", False) and random.random() < 0.5:
            a = a[::-1]
            boxes = vflip_boxes(boxes, size)
        # mild photometric jitter (kept small: faint structure carries the signal)
        if g.get("gamma"):
            gamma = random.uniform(*g["gamma"])
            a = np.power(np.clip(a, 0, 1), gamma)
        if g.get("contrast", 0):
            c = 1.0 + random.uniform(-g["contrast"], g["contrast"])
            a = (a - a.mean()) * c + a.mean()
        if g.get("brightness", 0):
            a = a + random.uniform(-g["brightness"], g["brightness"]) * 0.2
        if g.get("noise_std", 0):
            a = a + np.random.normal(0, g["noise_std"], a.shape).astype(np.float32)
        return np.clip(a, 0, 1).astype(np.float32), boxes


def collate(batch):
    return tuple(zip(*batch))


def sample_weights(records, cfg):
    s = cfg["sampler"]
    hard = set()
    if s.get("hard_list"):
        hard = {ln.strip() for ln in open(s["hard_list"]) if ln.strip()}
    w = []
    for r in records:
        x = s["class_weights"].get(r["kind"], 1.0) * s.get("subtype_weights", {}).get(r["subtype"], 1.0)
        if r["file"] in hard:
            x *= s.get("hard_weight", 3.0)
        w.append(x)
    return w


def make_train_loader(records, cfg, seed):
    ds = PNDataset(records, cfg, train=True)
    g = torch.Generator()
    g.manual_seed(seed)
    sampler = WeightedRandomSampler(sample_weights(records, cfg), num_samples=len(records),
                                    replacement=True, generator=g)
    nw = cfg["train"]["num_workers"]
    return DataLoader(ds, batch_size=cfg["train"]["batch_size"], sampler=sampler, num_workers=nw,
                      collate_fn=collate, pin_memory=torch.cuda.is_available(),
                      persistent_workers=nw > 0, worker_init_fn=_worker_init, drop_last=True)


def make_eval_loader(records, cfg, batch_size=None):
    ds = PNDataset(records, cfg, train=False)
    nw = cfg["train"]["num_workers"]
    return DataLoader(ds, batch_size=batch_size or cfg["train"]["batch_size"], shuffle=False,
                      num_workers=nw, collate_fn=collate, pin_memory=torch.cuda.is_available())


def _worker_init(worker_id):
    s = torch.initial_seed() % (2 ** 32)
    random.seed(s)
    np.random.seed(s)


# ------------------------------------------------------------------ model
def build_model(cfg):
    from torchvision.models import ResNet50_Weights
    from torchvision.models.detection import (FasterRCNN_ResNet50_FPN_V2_Weights,
                                              fasterrcnn_resnet50_fpn_v2)
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.rpn import AnchorGenerator

    m = cfg["model"]
    kw = dict(min_size=m["min_size"], max_size=m["max_size"], box_nms_thresh=m["box_nms_thresh"],
              box_detections_per_img=m["detections_per_img"], box_score_thresh=m["score_floor"])
    pre = m["pretrained"]
    if pre == "coco":
        model = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
                                           trainable_backbone_layers=m["trainable_backbone_layers"], **kw)
    elif pre == "imagenet":
        model = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=ResNet50_Weights.IMAGENET1K_V2,
                                           trainable_backbone_layers=m["trainable_backbone_layers"], **kw)
    else:
        model = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, **kw)

    sizes = tuple((int(s),) for s in m["anchor_sizes"])
    if len(sizes) != 5:
        raise ValueError("model.anchor_sizes needs exactly 5 values (one per FPN level)")
    model.rpn.anchor_generator = AnchorGenerator(sizes=sizes, aspect_ratios=((0.5, 1.0, 2.0),) * 5)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 3)     # background, pn, mimic
    return model


def set_train_mode(model):
    """Train mode, but keep the ResNet body's BatchNorm statistics fixed (small batches would make
    them noisy). Heads / FPN BatchNorm (torchvision's v2 recipe) keep training."""
    model.train()
    for m in model.backbone.body.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()


def set_loss_eval_mode(model):
    """Train mode (so the model returns losses) with every BatchNorm in inference mode,
    so computing a validation loss changes nothing."""
    model.train()
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()


def get_device(prefer=None):
    if prefer:
        return torch.device(prefer)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ inference
@torch.no_grad()
def predict(model, records, cfg, device, batch_size=None):
    """Run the detector; returns one result dict per record (ground truth + detections as numpy)."""
    model.eval()
    loader = make_eval_loader(records, cfg, batch_size)
    results = []
    for images, targets in loader:
        out = model([im.to(device) for im in images])
        for o, t in zip(out, targets):
            results.append(dict(
                gt_boxes=t["boxes"].numpy(), gt_labels=t["labels"].numpy(),
                boxes=o["boxes"].cpu().numpy(), scores=o["scores"].cpu().numpy(),
                labels=o["labels"].cpu().numpy()))
    return results


@torch.no_grad()
def validation_loss(model, records, cfg, device):
    """Loss on held-out data. Torchvision detectors only return losses in train mode, so BatchNorm
    is put in inference mode first (see set_loss_eval_mode) to leave the model untouched."""
    set_loss_eval_mode(model)
    loader = make_eval_loader(records, cfg)
    tot, n = 0.0, 0
    for images, targets in loader:
        images = [im.to(device) for im in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        losses = model(images, targets)
        tot += float(sum(losses.values())) * len(images)
        n += len(images)
    return tot / max(n, 1)


# ------------------------------------------------------------------ checkpoints
def save_checkpoint(path, model, optimizer, scheduler, scaler, epoch, best, bad_epochs, cfg, extra=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict() if optimizer else None,
                    scheduler=scheduler.state_dict() if scheduler else None,
                    scaler=scaler.state_dict() if scaler else None,
                    epoch=epoch, best=best, bad_epochs=bad_epochs, cfg=cfg, extra=extra or {}), path)


def load_model_from_checkpoint(path, cfg, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    c = dict(cfg)
    c["model"] = dict(cfg["model"], pretrained="none")      # weights come from the checkpoint
    model = build_model(c)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck
