#!/usr/bin/env python3
"""
STEP 2a (CPU, seconds): operating thresholds from the LOCKED TEST SET, one per model family, plus the tables the
ranking and the report need.

    python pn_search/thresholds.py --config pn_search/config_search.yaml

Reads the test-set predictions that the final test run already wrote (nothing is re-run, the test set is not touched):
    runs_bench/bench_v2_clean/<model>/test/fold0/predictions.csv          the six final CNNs
    runs_bench/bench_v2_clean/detector__frcnn/test/fold0/predictions.csv  the final Faster R-CNN, per object
Family score = mean of its members' P(PN) (detector family = the detector's PN score on the object).
Threshold of a family = the score that lets thresholds.mimic_fpr (default 1%) of the test MIMICS through.
Writes search_runs/<run>/thresholds.json and thresholds.txt with, per family: threshold, PN recall at it (Wilson 95%
interval), the mimic false-positive rate reached; and, for the consensus scheme:
  * how often 1, 2 or 3 families flag a test PN and a test mimic,
  * the rate expected for "all three flag a mimic" IF the families were independent (product of the single rates),
    next to the measured rate. The gap is the honest size of the consensus gain: the families share training data,
    labels and mostly the same pixels, so their mistakes are correlated.
  * Spearman correlations between family scores on mimics.

Note: choosing the threshold on the test set (as asked) means these test numbers describe the operating point that was
fitted to them, so they are slightly optimistic; --source cv uses the pooled CV predictions instead (CNN fold models,
detector fold models) and keeps the test set as an untouched check.
"""
import argparse
import json
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import search_common as S  # noqa: E402


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def rankdata(a):
    o = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    r[o] = np.arange(len(a))
    # average ties
    vals, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, r)
    return (sums / cnt)[inv]


def spearman(a, b):
    if len(a) < 3:
        return float("nan")
    ra, rb = rankdata(np.asarray(a)), rankdata(np.asarray(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def load_preds(cfg, source):
    """{model: {file: (y, p)}}"""
    root = Path(cfg["models"]["bench_runs"])
    out = {}
    for m in S.all_models(cfg):
        name = "detector__frcnn" if m == "detector" else m
        if source == "test":
            paths = [root / name / "test" / "fold0" / "predictions.csv"]
        else:
            paths = sorted((root / name / "cv").glob("fold*/predictions.csv"))
        paths = [p for p in paths if p.exists()]
        if not paths:
            sys.exit(f"no {source} predictions for model '{m}' under {root / name}. "
                     f"The final test run (README_final_test.md) writes them; check models.bench_runs.")
        d = {}
        for p in paths:
            for r in S.read_csv(p):
                d[r["file"]] = (int(float(r["y"])), float(r["p_pn"]))
        out[m] = d
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="pn_search/config_search.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = S.load_config(args.config, args.set)
    source = cfg["thresholds"].get("source", "test")
    alpha = float(cfg["thresholds"]["mimic_fpr"])
    preds = load_preds(cfg, source)
    files = sorted(set.intersection(*[set(d) for d in preds.values()]))
    lost = max(len(d) for d in preds.values()) - len(files)
    if not files:
        sys.exit("the models' prediction files share no images")
    y = np.array([preds[S.all_models(cfg)[0]][f][0] for f in files])
    fams = cfg["models"]["families"]
    fs = {f: np.mean([[preds[m][x][1] for x in files] for m in ms], axis=0) for f, ms in fams.items()}
    lines = [f"thresholds from the {'LOCKED TEST SET' if source == 'test' else 'pooled CV folds'}: "
             f"{(y == 1).sum()} PNe, {(y == 0).sum()} mimics"
             + (f" ({lost} images without a score from every model were left out)" if lost else ""),
             f"rule: each family lets {100 * alpha:.1f}% of the mimics through", ""]
    res = dict(source=source, mimic_fpr_target=alpha, n_pn=int((y == 1).sum()), n_mimic=int((y == 0).sum()),
               families={}, models={})
    flags_pn, flags_mi = {}, {}
    for f, s in fs.items():
        mi = np.sort(s[y == 0])
        k = int(math.floor(alpha * len(mi)))              # mimics allowed above the threshold
        thr = float(np.nextafter(mi[::-1][k], 1.0)) if k < len(mi) else 0.0
        fl = s >= thr
        tp, npn = int(fl[y == 1].sum()), int((y == 1).sum())
        fp, nmi = int(fl[y == 0].sum()), int((y == 0).sum())
        lo, hi = wilson(tp, npn)
        res["families"][f] = dict(members=fams[f], threshold=thr, pn_recall=tp / npn, pn_recall_ci=[lo, hi],
                                  mimic_fpr=fp / nmi, mimic_fpr_ci=list(wilson(fp, nmi)),
                                  mimic_scores_sorted=[float(v) for v in mi],
                                  pn_scores_sorted=[float(v) for v in np.sort(s[y == 1])])
        flags_pn[f], flags_mi[f] = fl[y == 1], fl[y == 0]
        lines.append(f"{f:11s} threshold {thr:.4f}   PN recall {100 * tp / npn:5.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"
                     f"   mimics through {fp}/{nmi} = {100 * fp / nmi:.2f}%")
    for m in S.all_models(cfg):
        s = np.array([preds[m][x][1] for x in files])
        mi = np.sort(s[y == 0])
        k = int(math.floor(alpha * len(mi)))
        res["models"][m] = dict(threshold=float(np.nextafter(mi[::-1][k], 1.0)) if k < len(mi) else 0.0)

    F = list(fs)
    lines += ["", "consensus on the test set (a family 'flags' = score >= its threshold):"]
    for name, fl, n in (("PNe", flags_pn, (y == 1).sum()), ("mimics", flags_mi, (y == 0).sum())):
        cnt = np.sum([fl[f] for f in F], axis=0)
        parts = [f"{k} families: {int((cnt == k).sum())}" for k in range(len(F) + 1)]
        lines.append(f"  {name:7s} " + ", ".join(parts))
    allm = np.all([flags_mi[f] for f in F], axis=0).mean()
    allp = np.all([flags_pn[f] for f in F], axis=0).mean()
    indep = float(np.prod([flags_mi[f].mean() for f in F]))
    res["consensus"] = dict(all_flag_mimic_rate=float(allm), all_flag_mimic_rate_if_independent=indep,
                            all_flag_pn_recall=float(allp),
                            ge2_flag_mimic_rate=float((np.sum([flags_mi[f] for f in F], 0) >= 2).mean()),
                            ge2_flag_pn_recall=float((np.sum([flags_pn[f] for f in F], 0) >= 2).mean()))
    nmi = int((y == 0).sum())
    lines += ["",
              f"all {len(F)} families flag a MIMIC: measured {100 * allm:.2f}% ({int(round(allm * nmi))}/{nmi}); "
              f"if they were independent it would be {100 * indep:.4f}%.",
              f"all {len(F)} families flag a PN (recall of the strictest tier): {100 * allp:.1f}%",
              "-> the measured joint rate is the one to believe; the independent product overstates the gain.", "",
              "Spearman correlation of family scores on mimics / on PNe:"]
    res["correlation"] = {}
    for a, b in combinations(F, 2):
        cm = spearman(fs[a][y == 0], fs[b][y == 0])
        cp = spearman(fs[a][y == 1], fs[b][y == 1])
        res["correlation"][f"{a}~{b}"] = dict(mimics=cm, pne=cp)
        lines.append(f"  {a:11s} ~ {b:11s}  mimics {cm:+.2f}   PNe {cp:+.2f}")
    out = S.run_dir(cfg) / "thresholds.json"
    json.dump(res, open(out, "w"), indent=1)
    (S.run_dir(cfg) / "thresholds.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
