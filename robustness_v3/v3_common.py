"""Shared helpers for the v3 analyses: reading the per-image predictions, AUC, group bootstrap. numpy + pandas only (matplotlib optional)."""
import re
from pathlib import Path

import numpy as np
import pandas as pd

VARIANT_RE = re.compile(r"^(?P<v>main|rgb|ha_r|ha_i)(?:_s(?P<s>\d+))?$")
LABEL = {"main": "Ha only", "ha_r": "Ha + r", "ha_i": "Ha + i", "rgb": "Ha + r + i (composite)"}
ORDER = ["main", "ha_r", "ha_i", "rgb"]


def auc(y, p):
    y, p = np.asarray(y), np.asarray(p, float)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    _, inv = np.unique(p, return_inverse=True)
    cnt = np.bincount(inv)
    ranks = (np.cumsum(cnt) - cnt / 2.0 + 0.5)[inv]
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def load_predictions(roots, split="cv"):
    """Reads <root>/<variant>[_s<k>]__<arch>/<split>/fold<j>/predictions.csv for the four variants of the ablation.
    Returns one frame: variant, arch, seed, fold, file, group, y, survey, snr, p_pn.  The locked test split is refused here:
    nothing in the v3 analyses is meant to touch it (see the README)."""
    if split == "test":
        raise SystemExit("refusing to read the locked test split: ask the owner first (see README_v3.md)")
    frames = []
    for root in roots:
        for f in sorted(Path(root).glob(f"*__*/{split}/fold*/predictions.csv")):
            vdir, arch = f.parents[2].name.split("__", 1)
            m = VARIANT_RE.match(vdir)
            if not m:
                continue
            df = pd.read_csv(f, usecols=lambda c: c in ("file", "group", "y", "survey", "snr", "p_pn", "fold", "channel"))
            df["variant"], df["arch"], df["seed"] = m.group("v"), arch, int(m.group("s") or 0)
            if "fold" not in df:
                df["fold"] = int(f.parent.name.replace("fold", ""))
            frames.append(df)
    if not frames:
        raise SystemExit(f"no predictions found under {roots}")
    d = pd.concat(frames, ignore_index=True)
    dup = d.duplicated(["variant", "arch", "seed", "file"]).sum()
    if dup:
        raise SystemExit(f"{dup} duplicated (variant, arch, seed, file) rows: the same run was found under two roots")
    return d


def group_index(groups):
    ug, inv = np.unique(np.asarray(groups), return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(ug) + 1))
    return [order[bounds[i]:bounds[i + 1]] for i in range(len(ug))]


def boot_indices(members, rng):
    pick = rng.integers(0, len(members), len(members))
    return np.concatenate([members[i] for i in pick])


def ci(vals, lo=2.5, hi=97.5):
    v = np.asarray([x for x in vals if x == x])
    return (float(np.percentile(v, lo)), float(np.percentile(v, hi))) if len(v) else (float("nan"), float("nan"))
