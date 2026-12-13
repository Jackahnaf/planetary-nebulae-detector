#!/usr/bin/env python3
"""Download the pretrained Faster R-CNN weights once (run on a login node, which has internet),
so training jobs on compute nodes find them in the cache.   python prepare_weights.py"""
import argparse
import pndet_torch as T
from pndet_common import load_config

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
args = ap.parse_args()
cfg = load_config(args.config)
model = T.build_model(cfg)
print(f"model built OK (pretrained={cfg['model']['pretrained']}); "
      f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters")
