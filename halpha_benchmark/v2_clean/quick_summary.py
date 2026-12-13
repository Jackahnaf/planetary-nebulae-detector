#!/usr/bin/env python3
"""Quick look at finished bench_v2_clean runs before the full report: one line per model/split, fold AUCs and mean.
    python halpha_benchmark/quick_summary.py [runs_bench/bench_v2_clean]"""
import json
import sys
from collections import defaultdict
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "runs_bench/bench_v2_clean")
res = defaultdict(dict)
for m in sorted(root.glob("*/*/fold*/metrics.json")):
    d = json.load(open(m))
    res[(d["variant"] + "__" + d["arch"], d["split"])][d["fold"]] = d
print(f"{'model':28s}{'split':18s}{'folds':>6s}  {'AUC per fold':34s}{'mean AUC':>9s}{'bal.acc':>8s}{'R@5%FPR':>8s}{'best ep':>9s}")
for (model, split), folds in sorted(res.items()):
    ds = [folds[k] for k in sorted(folds)]
    auc = [d["auc"] for d in ds]
    print(f"{model:28s}{split:18s}{len(ds):6d}  {' '.join(f'{a:.3f}' for a in auc):34s}{sum(auc) / len(auc):9.3f}"
          f"{sum(d['balanced_acc'] for d in ds) / len(ds):8.3f}"
          f"{sum(d['pn_recall_at_5pct_mimic_fpr'] for d in ds) / len(ds):8.3f}"
          f"{' '.join(str(d['best_epoch']) for d in ds):>9s}")
n = sum(len(v) for v in res.values())
print(f"\n{n} of 30 runs finished (expected: 12 main cv, 6 survey, 12 rgb cv)")
