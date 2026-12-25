"""
PyTorch side of the benchmark: dataset, ResNet / ConvNeXt builders, training loop pieces, inference, Grad-CAM.
"""
import math
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

import bench_common as B

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def to_tensor(crop):
    """(H, W) or (H, W, 3) in [0,1] -> normalised 3xHxW. Single channel is replicated to 3."""
    if crop.ndim == 2:
        t = torch.from_numpy(np.ascontiguousarray(crop))[None].expand(3, -1, -1)
    else:
        t = torch.from_numpy(np.ascontiguousarray(crop.transpose(2, 0, 1)))
    return (t - MEAN) / STD


class CropDataset(Dataset):
    def __init__(self, records, cfg, train, label_key="y", classes=None, inject=None):
        self.records, self.cfg, self.train, self.inject = records, cfg, train, inject
        self.classes = classes
        self.label_key = label_key
        self.epoch = 0

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        # training: a fresh random stream per draw (seeded per worker); evaluation: deterministic
        rng = random.Random(random.getrandbits(31)) if self.train else None
        crop = B.prepare(r, self.cfg, train=self.train, rng=rng, inject=self.inject)
        y = self.classes.index(r["label_sub"]) if self.classes else int(r["y"])
        return to_tensor(crop), y, i


def balanced_weights(records, cfg):
    """PN and mimic drawn equally; inside the mimics every subtype equally."""
    if not cfg["train"].get("balance", True):
        return np.ones(len(records))
    kinds = np.array([r["kind"] for r in records])
    subs = np.array([r["subtype"] for r in records])
    w = np.zeros(len(records))
    npn = max(1, (kinds == "pn").sum())
    w[kinds == "pn"] = 0.5 / npn
    msubs = sorted(set(subs[kinds == "mimic"]))
    for s in msubs:
        m = (kinds == "mimic") & (subs == s)
        w[m] = 0.5 / len(msubs) / m.sum()
    return w


def worker_init(_):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def train_loader(records, cfg, classes=None, seed=0):
    ds = CropDataset(records, cfg, True, classes=classes)
    w = balanced_weights(records, cfg)
    g = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(records), replacement=True, generator=g)
    t = cfg["train"]
    return DataLoader(ds, batch_size=t["batch_size"], sampler=sampler, num_workers=t["num_workers"],
                      worker_init_fn=worker_init, drop_last=len(records) > t["batch_size"],
                      persistent_workers=t["num_workers"] > 0, pin_memory=torch.cuda.is_available())


def eval_loader(records, cfg, classes=None, inject=None):
    ds = CropDataset(records, cfg, False, classes=classes, inject=inject)
    t = cfg["train"]
    return DataLoader(ds, batch_size=t["batch_size"], shuffle=False, num_workers=t["num_workers"],
                      pin_memory=torch.cuda.is_available())


# ------------------------------------------------------------------------------------------------ models
def build_model(arch, n_out, pretrained="imagenet", drop=0.2):
    import torchvision.models as tvm
    w = pretrained == "imagenet"
    if arch in ("resnet18", "resnet34", "resnet50"):
        weights = {"resnet18": tvm.ResNet18_Weights, "resnet34": tvm.ResNet34_Weights,
                   "resnet50": tvm.ResNet50_Weights}[arch].DEFAULT if w else None
        m = getattr(tvm, arch)(weights=weights)
        m.fc = nn.Sequential(nn.Dropout(drop), nn.Linear(m.fc.in_features, n_out))
        m._head = m.fc
        m._cam_layer = m.layer4
    elif arch in ("convnext_tiny", "convnext_small"):
        weights = {"convnext_tiny": tvm.ConvNeXt_Tiny_Weights,
                   "convnext_small": tvm.ConvNeXt_Small_Weights}[arch].DEFAULT if w else None
        m = getattr(tvm, arch)(weights=weights)
        lin = m.classifier[2]
        m.classifier[2] = nn.Sequential(nn.Dropout(drop), nn.Linear(lin.in_features, n_out))
        m._head = m.classifier[2]
        m._cam_layer = m.features[-1]
    else:
        raise ValueError(f"unknown model.arch '{arch}'")
    return m


def param_groups(model, lr, mult, wd):
    head = set(id(p) for p in model._head.parameters())
    hp, bp_decay, bp_no = [], [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if id(p) in head:
            hp.append(p)
        elif p.ndim <= 1:
            bp_no.append(p)
        else:
            bp_decay.append(p)
    return [dict(params=bp_decay, lr=lr * mult, weight_decay=wd), dict(params=bp_no, lr=lr * mult, weight_decay=0.0),
            dict(params=hp, lr=lr, weight_decay=wd)]


def cosine_lambda(total, warm):
    def f(it):
        if it < warm:
            return (it + 1) / max(1, warm)
        p = (it - warm) / max(1, total - warm)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
    return f


def pn_prob(logits, classes):
    """P(PN) from either head: binary -> softmax[1]; subtype -> softmax['pn']."""
    pr = torch.softmax(logits.float(), 1)
    if classes is None:
        return pr[:, 1], pr
    return pr[:, classes.index("pn")], pr


@torch.no_grad()
def predict(model, records, cfg, device, classes=None, tta=True, inject=None, features=False):
    model.eval()
    loader = eval_loader(records, cfg, classes, inject)
    p_all, pr_all, feats = [], [], []
    feat_buf = {}
    hook = None
    if features:
        hook = model._head.register_forward_hook(lambda m, i, o: feat_buf.__setitem__("f", i[0].detach()))
    for x, _, _ in loader:
        x = x.to(device, non_blocking=True)
        views = [x]
        if tta:
            views = [torch.rot90(x, k, (2, 3)) for k in range(4)]
            views += [torch.flip(v, (3,)) for v in views]
        ps, prs, fs = [], [], []
        for v in views:
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                lo = model(v)
            p, pr = pn_prob(lo, classes)
            ps.append(p)
            prs.append(pr)
            if features:
                fs.append(feat_buf["f"].float())
        p_all.append(torch.stack(ps).mean(0).cpu())
        pr_all.append(torch.stack(prs).mean(0).cpu())
        if features:
            feats.append(torch.stack(fs).mean(0).cpu().half())
    if hook:
        hook.remove()
    out = (torch.cat(p_all).numpy(), torch.cat(pr_all).numpy())
    if features:
        return out + (torch.cat(feats).numpy(),)
    return out


# ------------------------------------------------------------------------------------------------ Grad-CAM
class GradCAM:
    """Grad-CAM (Selvaraju et al. 2017) on the last convolutional stage (ResNet layer4 / ConvNeXt last stage)."""

    def __init__(self, model):
        self.model = model
        self.act = self.grad = None
        self.h1 = model._cam_layer.register_forward_hook(self._fwd)

    def _fwd(self, m, i, o):
        self.act = o
        if o.requires_grad:                        # forward passes under no_grad (predictions) are ignored
            o.register_hook(lambda g: setattr(self, "grad", g))

    def __call__(self, x, target_index):
        """x: 1x3xHxW. Returns (cam HxW in [0,1] summing to 1, logits)."""
        self.model.zero_grad(set_to_none=True)
        x = x.requires_grad_(True)
        lo = self.model(x)
        lo[0, target_index].backward()
        w = self.grad.mean((2, 3), keepdim=True)
        cam = torch.relu((w * self.act).sum(1, keepdim=True))
        cam = torch.nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().cpu().numpy()
        s = cam.sum()
        return (cam / s if s > 0 else np.full_like(cam, 1.0 / cam.size)), lo.detach()

    def close(self):
        self.h1.remove()


def load_checkpoint(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    classes = ck.get("classes")
    m = build_model(cfg["model"]["arch"], len(classes) if classes else 2, pretrained="none",
                    drop=cfg["model"].get("drop_rate", 0.2))
    m.load_state_dict(ck["model"])
    return m.to(device), cfg, classes
