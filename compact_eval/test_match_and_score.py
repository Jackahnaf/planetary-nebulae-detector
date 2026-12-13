#!/usr/bin/env python3
"""Synthetic self-test for match_and_score.py (numpy only). Nothing here uses real data.
    python -I test_match_and_score.py
A planted brightness leak must show up as: high S/N-only AUC before matching, ~0.5 after, and a matched model AUC
that is lower than the unmatched one for the leaky model but NOT for the honest model."""
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
rng = np.random.default_rng(1)
rows = []
n_pn, n_mi = 300, 300
for kind in ("pn", "mimic"):
    n = n_pn if kind == "pn" else n_mi
    for i in range(n):
        y = 1 if kind == "pn" else 0
        snr = float(np.exp(rng.normal(2.6 if y else 1.6, 0.8)))          # PNe are brighter
        size = float(np.exp(rng.normal(1.1, 0.25)))                       # same size distribution
        shape = rng.normal(1.2 * y, 0.6)                                  # the 'real' morphology signal
        honest = 1 / (1 + np.exp(-(2.0 * shape - 1.2)))
        leaky = 1 / (1 + np.exp(-(0.5 * shape + 1.6 * np.log10(1 + snr) - 2.0)))
        for model, p in (("honest", honest), ("leaky", leaky)):
            rows.append(dict(variant=model, arch="toy", file=f"{kind}_{i}.png", name=f"{kind}_{i}",
                             group=f"{kind}:{kind}_{i}", kind=kind, subtype="hii_region" if not y else "pn", y=y,
                             snr=snr, obj_arcsec=size, p_all=p, p_unseen=p))
tmp = Path(tempfile.mkdtemp())
pred = tmp / "pred.csv"
with open(pred, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
r = subprocess.run([sys.executable, "-I", str(here / "match_and_score.py"), "--pred", str(pred),
                    "--out", str(tmp / "res"), "--boot", "200"], capture_output=True, text=True)
print(r.stdout[-2500:])
assert r.returncode == 0, r.stderr
res = {(x["variant"], x["subset"]): x for x in csv.DictReader(open(tmp / "res.csv"))}
g = lambda m, s, k: float(res[(m, s)][k])
assert g("honest", "all", "snr_only_auc") > 0.75, "planted brightness difference not visible before matching"
assert abs(g("honest", "snr_matched", "snr_only_auc") - 0.5) < 0.08, "matching did not remove the brightness difference"
assert abs(g("honest", "snr_matched", "smd_snr_pn_minus_mimic")) < 0.15
drop_leaky = g("leaky", "all", "auc") - g("leaky", "snr_matched", "auc")
drop_honest = g("honest", "all", "auc") - g("honest", "snr_matched", "auc")
print(f"AUC drop after matching: leaky {drop_leaky:.3f}, honest {drop_honest:.3f}")
assert drop_leaky > drop_honest + 0.03, "leaky model should lose more than the honest one"
print("SELF-TEST OK")
