"""
Torch side of the search: loading the trained models, the dense (fully convolutional) CNN scan, exact crop scoring
and the detector scan.

Dense scan. A CNN was trained on one object-centred crop (side = crop_context x box, at least crop_min_px, resized to
224 px). Sliding that window over a tile is the same as running the network once on the whole (resized) tile and
applying its head at every position of the last feature map: global average pooling over a 7 x 7 block of a
224 px-input feature map is a 7 x 7 average pool with stride 1 on a larger map. One pass then gives a P(PN) map with
a window every 32 input px (= side / 7 tile px). Near a window's border the network sees real neighbouring sky instead
of the crop's edge, so a map value is close to, not identical with, the crop score. That is why every proposal is
re-scored afterwards with the exact training-style crop (exact_scores, with the 8-fold test-time augmentation).
check_dense() measures the difference on real tiles.
"""
import math
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F

import bench_common as B
import bench_torch as T


# ------------------------------------------------------------------------------------------------ images
class TileCache:
    def __init__(self, n=256):
        self.n, self.d = n, OrderedDict()

    def rgb(self, path):
        if path in self.d:
            self.d.move_to_end(path)
            return self.d[path]
        a = B.load_rgb_u8(path)
        self.d[path] = a
        if len(self.d) > self.n:
            self.d.popitem(last=False)
        return a


# ------------------------------------------------------------------------------------------------ CNNs
def load_cnn(path, device):
    model, cfg, classes = T.load_checkpoint(path, device)
    model.eval()
    arch = cfg["model"]["arch"]
    d = cfg["data"]
    if d.get("crop", "box") != "box" or d.get("mask", "none") not in (None, "none"):
        raise SystemExit(f"{path}: only box-crop models without masking can scan the sky (crop={d.get('crop')}, "
                         f"mask={d.get('mask')})")
    return dict(model=model, cfg=cfg, classes=classes, arch=arch, channel=d.get("channel", "halpha"),
                context=float(d.get("crop_context", 2.5)), min_px=float(d.get("crop_min_px", 64)),
                input=int(d.get("input_size", 224)), stretch=d.get("stretch", "none"))


def _pn_index(classes):
    return 1 if classes is None else classes.index("pn")


def dense_logits(m, x):
    """x: (N, 3, H, W) normalised. Returns logits map (N, n_out, h, w): one window per position."""
    net, arch = m["model"], m["arch"]
    if arch.startswith("resnet"):
        f = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        f = net.layer4(net.layer3(net.layer2(net.layer1(f))))
        f = F.avg_pool2d(f, 7, 1)
        lin = net.fc[1]
    elif arch.startswith("convnext"):
        f = net.features(x)
        f = F.avg_pool2d(f, 7, 1)
        f = net.classifier[0](f)                     # LayerNorm2d, per position
        lin = net.classifier[2][1]
    else:
        raise ValueError(arch)
    return torch.einsum("nchw,oc->nohw", f.float(), lin.weight.float()) + lin.bias.float()[None, :, None, None]


def _channels(rgb_u8, channel):
    a = B.select_channel(rgb_u8, channel)
    return np.repeat(a[..., None], 3, axis=2) if a.ndim == 2 else a


@torch.no_grad()
def dense_scan_tiles(m, rgbs, windows, floor, device, max_keep=30):
    """rgbs: list of (H, W, 3) uint8 tiles of one size. Returns per tile a list of proposals
    (score, x, y, box_px, window_px) after peak finding and cross-window suppression."""
    size = rgbs[0].shape[0]
    x0 = torch.stack([torch.from_numpy(_channels(a, m["channel"]).transpose(2, 0, 1).copy()) for a in rgbs]).to(device)
    mean, std = T.MEAN.to(device)[None], T.STD.to(device)[None]
    pi = _pn_index(m["classes"])
    out = [[] for _ in rgbs]
    for W in windows:
        side = max(float(W), m["min_px"])
        P = int(math.ceil(side / 2.0))
        xp = F.pad(x0, (P, P, P, P), mode="reflect") if P < size else F.pad(x0, (P, P, P, P), mode="replicate")
        rz = int(round((size + 2 * P) * m["input"] / side))
        if rz < m["input"]:
            continue
        xr = F.interpolate(xp, size=(rz, rz), mode="bilinear", align_corners=False, antialias=False)
        xr = (xr - mean) / std
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            lo = dense_logits(m, xr)
        p = torch.softmax(lo.float(), 1)[:, pi]                           # (N, h, w)
        peak = (p == F.max_pool2d(p[:, None], 3, 1, 1)[:, 0]) & (p >= floor)
        k = (size + 2 * P) / rz                                          # padded-tile px per resized px
        box = side / m["context"]
        for n, j, i in torch.nonzero(peak).tolist():
            cx = (32 * i + m["input"] / 2.0) * k - P
            cy = (32 * j + m["input"] / 2.0) * k - P
            if -0.5 <= cx <= size + 0.5 and -0.5 <= cy <= size + 0.5:
                out[n].append((float(p[n, j, i]), cx, cy, box, side))
    return [suppress(o, max_keep) for o in out]


def suppress(props, max_keep):
    """Greedy: keep the best proposal, drop others whose centre lies within half the larger box."""
    props = sorted(props, key=lambda t: -t[0])
    keep = []
    for p in props:
        if all(math.hypot(p[1] - q[1], p[2] - q[2]) > 0.5 * max(p[3], q[3]) for q in keep):
            keep.append(p)
            if len(keep) >= max_keep:
                break
    return keep


@torch.no_grad()
def exact_scores(m, items, cache, device, tta=True, batch=128):
    """items: list of (tile_path, cx, cy, box_px). The crop exactly as in training/evaluation (bench_common.prepare
    with crop=box: side = max(context * box, min_px), reflect padding, bilinear resample, same stretch), scored with
    the same 8-view test-time augmentation as bench_torch.predict. Returns P(PN) per item."""
    pi = _pn_index(m["classes"])
    res = np.zeros(len(items), np.float32)
    for s in range(0, len(items), batch):
        xs = []
        for path, cx, cy, box in items[s: s + batch]:
            a = B.select_channel(cache.rgb(path), m["channel"])
            side = max(m["context"] * box, m["min_px"])
            crop, _ = B.extract_crop(a, cx, cy, side, m["input"])
            crop = np.clip(B.stretch(crop, m["stretch"]), 0, 1).astype(np.float32)
            xs.append(T.to_tensor(crop))
        x = torch.stack(xs).to(device)
        views = [x]
        if tta:
            views = [torch.rot90(x, k, (2, 3)) for k in range(4)]
            views += [torch.flip(v, (3,)) for v in views]
        ps = []
        for v in views:
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                lo = m["model"](v)
            ps.append(torch.softmax(lo.float(), 1)[:, pi])
        res[s: s + len(xs)] = torch.stack(ps).mean(0).cpu().numpy()
    return res


@torch.no_grad()
def check_dense(m, tile_paths, cache, device, windows, n=200, seed=0):
    """Compare dense-map values with exact single-view crop scores at the same windows (random positions)."""
    rng = np.random.default_rng(seed)
    dense, exact = [], []
    for path in tile_paths:
        rgb = cache.rgb(path)
        size = rgb.shape[0]
        props = dense_scan_tiles(m, [rgb], windows, floor=0.0, device=device, max_keep=10 ** 6)[0]
        if not props:
            continue
        pick = rng.choice(len(props), size=min(len(props), max(1, n // len(tile_paths))), replace=False)
        sel = [props[i] for i in pick if 0 <= props[i][1] <= size and 0 <= props[i][2] <= size]
        if not sel:
            continue
        ex = exact_scores(m, [(path, p[1], p[2], p[3]) for p in sel], cache, device, tta=False)
        dense += [p[0] for p in sel]
        exact += list(ex)
    d, e = np.array(dense), np.array(exact)
    if len(d) < 3:
        return dict(n=len(d))
    return dict(n=len(d), pearson=float(np.corrcoef(d, e)[0, 1]), mean_abs_diff=float(np.abs(d - e).mean()),
                agree_at_0p5=float(((d >= 0.5) == (e >= 0.5)).mean()))


# ------------------------------------------------------------------------------------------------ detector
def load_detector(ckpt, config_path, device):
    import pndet_common as PC
    import pndet_torch as PT
    dcfg = PC.load_config(config_path, [])
    model, _ = PT.load_model_from_checkpoint(ckpt, dcfg, device)
    return model, dcfg


@torch.no_grad()
def detector_scan(model, dcfg, paths, device, floor, batch=8):
    """PN-class boxes per tile after the evaluation's class-agnostic NMS. Returns per tile [(score, x0, y0, x1, y1)]."""
    import pndet_metrics as PM
    import pndet_torch as PT
    recs = [dict(path=p, file=p, boxes=np.zeros((0, 4), np.float32), labels=np.zeros(0, np.int64)) for p in paths]
    res = PM.prepare_results(PT.predict(model, recs, dcfg, device, batch_size=batch), dcfg)
    out = []
    for r in res:
        keep = (np.asarray(r["labels"]) == 1) & (np.asarray(r["scores"]) >= floor)
        out.append([(float(s), *map(float, b)) for b, s in zip(np.asarray(r["boxes"])[keep], np.asarray(r["scores"])[keep])])
    return out
