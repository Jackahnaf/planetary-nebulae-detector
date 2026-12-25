#!/usr/bin/env python3
"""Self-test on synthetic data: the split builders, the collectors and all three analysis scripts. Needs numpy only.
    python robustness_p23/test_p23.py"""
import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from p23_splits import equal_size_splits, snr_matched_subset, survey_pools  # noqa: E402

rng = np.random.default_rng(1)

# ---------------------------------------------------------------- split builders
info, cluster, files = {}, {}, []
for i in range(1800):
    sv = "iphas" if (i // 2) % 3 == 0 else "vphas"                    # IPHAS small, VPHAS+ large (the paper's asymmetry)
    y = int(((i // 2) * 7919) % 2)                                # one label per object
    f = f"img{i}.jpg"
    info[f] = dict(survey=sv, l=float(rng.uniform(60, 200) if sv == "iphas" else rng.uniform(270, 350)), y=y)
    cluster[f] = i // 2                                        # two frames per object
    files.append(f)
info["img0.jpg"]["l"] = 30.0                                   # inside the overlap zone -> must be dropped
pool = survey_pools(info, files, {"img3.jpg"}, cluster, 25.0, 45.0)
assert all(f != "img0.jpg" and f != "img3.jpg" for s in pool for f, _, _ in pool[s])
assert len(pool["vphas"]) > 2 * len(pool["iphas"]) * 0.9
eq, rows = equal_size_splits(pool, K=4, within_frac=0.3, seed=3)
for name, s, o in (("eq_train_iphas", "iphas", "vphas"), ("eq_train_vphas", "vphas", "iphas")):
    assert len(eq[name]) == 4
    for fd in eq[name]:
        tr, va = set(fd["train"]), set(fd["val"])
        assert not tr & va, "train/val overlap"
        trc = {cluster[f] for f in tr}
        within = [f for f in va if info[f]["survey"] == s]
        other = [f for f in va if info[f]["survey"] == o]
        assert not trc & {cluster[f] for f in within}, "a cluster is in both the training and within-test part"
        assert {f for f, _, _ in pool[o]} == set(other), "cross-survey part must be the whole other survey"
        assert all(info[f]["survey"] == s for f in tr)
for d in range(4):
    a = [r for r in rows if r["draw"] == d]
    assert a[0]["n_train_pn"] == a[1]["n_train_pn"] and a[0]["n_train_mimic"] == a[1]["n_train_mimic"], "sizes differ"
print("equal-size splits OK:", {k: (r["n_train_pn"], r["n_train_mimic"]) for k, r in enumerate(rows[::2])})

y = rng.integers(0, 2, 3000)
snr = np.where(y == 1, 10 ** rng.normal(1.0, 0.4, 3000), 10 ** rng.normal(0.4, 0.4, 3000))
keep, st = snr_matched_subset([f"f{i}" for i in range(3000)], y, list(snr), 0.10)
assert abs(st["smd_after"]) < 0.05 < abs(st["smd_before"]), st
assert st["pn_kept"] == st["mimic_kept"]
print(f"S/N-matched training set OK: SMD {st['smd_before']:+.2f} -> {st['smd_after']:+.2f}, kept {st['pn_kept']}+{st['mimic_kept']}")

# ---------------------------------------------------------------- fake run tree + the three analysis scripts
tmp = Path(tempfile.mkdtemp())
runs = tmp / "runs" / "exp"


def write_preds(path, ys, ps, svs, snrs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "name", "group", "kind", "subtype", "y", "survey", "snr", "obj_arcsec", "diam_source", "p_pn", "fold"])
        for i, (yy, pp, sv, sn) in enumerate(zip(ys, ps, svs, snrs)):
            w.writerow([f"{path.parent.name}_{i}", f"o{i}", f"g{path.parent.name}_{i // 2}", "pn" if yy else "mimic",
                        "hash_rej" if not yy else "", yy, sv, f"{sn:.4f}", f"{rng.uniform(4, 30):.2f}", "catalog", f"{pp:.5f}", 0])


for fold in range(4):
    n = 500
    yy = rng.integers(0, 2, n)
    sn = np.where(yy == 1, 10 ** rng.normal(0.9, 0.5, n), 10 ** rng.normal(0.4, 0.5, n))
    pp = 1 / (1 + np.exp(-(3.0 * (yy - 0.5) + rng.normal(0, 1.2, n))))      # an honest model: not brightness-driven
    write_preds(runs / "main__resnet18" / "cv" / f"fold{fold}" / "predictions.csv", yy, pp, ["iphas"] * n, sn)
for ts, o in (("iphas", "vphas"), ("vphas", "iphas")):
    for d in range(3):
        n = 400
        yy = rng.integers(0, 2, n)
        sv = [ts] * 150 + [o] * 250
        sep = np.where(np.array(sv) == ts, 3.0, 2.0 if ts == "vphas" else 1.4)
        pp = 1 / (1 + np.exp(-(sep * (yy - 0.5) + rng.normal(0, 1.0, n))))
        write_preds(runs / "main__resnet18" / f"eq_train_{ts}" / f"fold{d}" / "predictions.csv", yy, pp, sv, 10 ** rng.normal(0.6, 0.4, n))

env = dict(os.environ, PYTHONPATH=str(HERE))
def run(*a):
    r = subprocess.run([sys.executable, *map(str, a)], capture_output=True, text=True, env=env, cwd=HERE)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout

run(HERE / "collect_existing.py", "--runs-dir", tmp / "runs", "--experiment", "exp", "--variants", "main", "--archs", "resnet18",
    "--splits", "cv", "--out", tmp / "pred.csv")
out = run(HERE / "match_and_score.py", "--pred", tmp / "pred.csv", "--out", tmp / "ms", "--boot", 100, "--min-per-class", 10)
assert "snr_matched" in out and (tmp / "ms.csv").exists()
out = run(HERE / "brightness_report.py", "--pred", tmp / "pred.csv", "--out", tmp / "br", "--boot", 100, "--min-per-class", 10)
assert "Q1 faintest" in out
out = run(HERE / "analyze_equal_survey.py", "--runs-dir", tmp / "runs", "--experiment", "exp", "--out", tmp / "eq")
assert "within AUC" in out and "Direction asymmetry" in out
print(out)
print("SELF-TEST OK")
