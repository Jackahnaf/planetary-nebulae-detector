#!/usr/bin/env python3
"""Fake predictions in the layout train_cls.py writes, for testing the v3 analysis scripts (no data or torch needed).
    python make_synthetic_v3.py <out_dir>   -> <out_dir>/bench_v2_clean and <out_dir>/bench_v3_seeds
Planted truth: Ha < Ha+r < Ha+i < Ha+r+i in separating power; seed noise SD ~0.5 logit; scores are over-confident for PNe."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(sys.argv[1])
rng = np.random.default_rng(1)
n, n_groups = 1200, 600
y = (rng.random(n) < 0.6).astype(int)
group = rng.integers(0, n_groups, n)
group = np.array([f"g{g}_{yy}" for g, yy in zip(group, y)])
fold = np.array([hash(g) % 4 for g in group]) if False else np.array([int(g.split("_")[0][1:]) % 4 for g in group])
survey = np.where(rng.random(n) < 0.3, "iphas", "vphas")
snr = np.exp(rng.normal(1.0 + 0.8 * y, 0.8))
sep = {"main": 2.0, "ha_r": 2.2, "ha_i": 2.4, "rgb": 2.7}
latent = rng.normal(size=n)          # image difficulty shared by all models
for v, d in sep.items():
    for arch, arch_shift in (("resnet18", 0.0), ("resnet50", -0.1), ("convnext_tiny", 0.1)):
        for seed in range(3):
            if seed == 0 and v in ("main", "rgb"):
                root = out / "bench_v2_clean"
            else:
                root = out / "bench_v3_seeds"
            vname = v if seed == 0 else f"{v}_s{seed}"
            r = np.random.default_rng(hash((v, arch, seed)) % 2**32)
            logit = (2 * y - 1) * (d + arch_shift) / 2 + 0.7 * latent + r.normal(0, 0.5, n)
            logit = np.where(y == 1, logit * 1.4, logit)           # over-confident PNe
            p = 1 / (1 + np.exp(-logit))
            for k in range(4):
                m = fold == k
                df = pd.DataFrame(dict(file=[f"f{i}" for i in np.where(m)[0]], group=group[m], y=y[m], survey=survey[m],
                                       snr=snr[m], p_pn=p[m], fold=k, channel=v))
                f = root / f"{vname}__{arch}" / "cv" / f"fold{k}"
                f.mkdir(parents=True, exist_ok=True)
                df.to_csv(f / "predictions.csv", index=False)
print("written", out)
