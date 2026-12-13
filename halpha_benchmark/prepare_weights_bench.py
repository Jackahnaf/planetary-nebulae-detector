#!/usr/bin/env python3
"""
Download the ImageNet weights once on the LOGIN node (compute nodes may have no internet).

Weights go to $TORCH_HOME/hub/checkpoints (default: ./torch_cache next to this script's working folder), NOT to
~/.cache/torch, because a home quota fills up fast. Run from the project folder:

    export TORCH_HOME=$PWD/torch_cache      # or any folder in your work space
    python prepare_weights_bench.py

Only the models used in bench_jobs.txt are fetched (about 0.35 GB in total).
"""
import os

os.environ.setdefault("TORCH_HOME", os.path.join(os.getcwd(), "torch_cache"))
import torchvision.models as tvm

print("weights folder:", os.environ["TORCH_HOME"])
for name, w in [("resnet18", tvm.ResNet18_Weights), ("resnet50", tvm.ResNet50_Weights),
                ("convnext_tiny", tvm.ConvNeXt_Tiny_Weights)]:
    getattr(tvm, name)(weights=w.DEFAULT)
    print("ok", name)
