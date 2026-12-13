#!/usr/bin/env python3
"""
Adds the new splits for problems 2 and 3 to a COPY of splits_bench_v2.json (the original is never touched):

  cv_snrm            the 4 CV folds, but every fold's TRAINING part is thinned to a 1:1 S/N-matched set (PNe and mimics
                     of the same H-alpha S/N). The validation part is unchanged, so scores stay comparable.
  dev_snrm           the same thinning of the whole development set, for the one final locked-test run (train_cls.py
                     --split test --train-key dev_snrm). Do not use it until the CV results look good.
  eq_train_iphas /   equal-size cross-survey training (problem 3): both surveys are cut to exactly the same number of
  eq_train_vphas     PNe and mimics, K random draws; each model is validated on its own survey's held-out part AND the
                     whole other survey. See README_p23.md.

    python robustness_p23/make_p23_splits.py --config halpha_benchmark/config_bench_v2.yaml [--draws 5] [--caliper 0.10]
Run from ~/pn_project with PYTHONPATH containing ~/pn_project, ~/pn_project/halpha_benchmark and robustness_p23.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_common as B  # noqa: E402
from p23_splits import equal_size_splits, snr_matched_subset, survey_pools  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="halpha_benchmark/config_bench_v2.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--out", default=None, help="default: <bench_splits>.json with _p23 added to the name")
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--within-frac", type=float, default=0.3)
    ap.add_argument("--caliper", type=float, default=0.10, help="max difference in signed log10 S/N inside a pair")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = B.load_config(args.config, args.set)
    src = cfg["paths"]["bench_splits"]
    out = args.out or src.replace(".json", "_p23.json")
    sp = json.load(open(src))
    recs = B.load_bench_records(cfg, verbose=False)
    by = {r["file"]: r for r in recs}
    excl = set(sp.get("exclude", []))

    # ---------------- problem 2: S/N-matched training sets
    print("PROBLEM 2: S/N-matched training sets (validation parts unchanged)")
    sp["cv_snrm"] = []
    for k, fd in enumerate(sp["cv"]):
        tr = [f for f in fd["train"] if f in by and f not in excl]
        keep, st = snr_matched_subset(tr, [by[f]["y"] for f in tr], [by[f]["snr"] for f in tr], args.caliper)
        sp["cv_snrm"].append(dict(train=keep, val=fd["val"]))
        print(f"  fold {k}: train {st['pn_in']} PN + {st['mimic_in']} mimic -> kept {st['pn_kept']} + {st['mimic_kept']}"
              f"   S/N SMD {st['smd_before']:+.2f} -> {st['smd_after']:+.2f}   (no S/N value: {st['no_snr']})")
    dv = [f for f in sp["dev"] if f in by and f not in excl]
    keep, st = snr_matched_subset(dv, [by[f]["y"] for f in dv], [by[f]["snr"] for f in dv], args.caliper)
    sp["dev_snrm"] = keep
    print(f"  dev  : {st['pn_in']} PN + {st['mimic_in']} mimic -> kept {st['pn_kept']} + {st['mimic_kept']}"
          f"   S/N SMD {st['smd_before']:+.2f} -> {st['smd_after']:+.2f}")

    # ---------------- problem 3: equal-size cross-survey training
    print("\nPROBLEM 3: equal-size cross-survey training")
    lo, hi = B.SURVEY_OVERLAP_L
    info = {}
    for f, r in by.items():
        l, _ = B.radec_to_lb(r["ra"], r["dec"])
        info[f] = dict(survey=r["survey"], l=l, y=r["y"])
    pool = survey_pools(info, sp["dev"], excl, sp.get("cluster", {}), lo, hi)
    for s in pool:
        print(f"  {s} pool: {sum(1 for _, y, _ in pool[s] if y == 1)} PN + {sum(1 for _, y, _ in pool[s] if y == 0)} mimic "
              f"in {len({c for *_, c in pool[s]})} clusters")
    eq, rows = equal_size_splits(pool, K=args.draws, within_frac=args.within_frac, seed=args.seed)
    sp.update(eq)
    B.write_csv("p23_equal_size_draws.csv", rows)
    for r in rows[:2]:
        print(f"  draw {r['draw']} {r['train_survey']}: train {r['n_train_pn']} PN + {r['n_train_mimic']} mimic; "
              f"within-test {r['within_test_pn']} + {r['within_test_mimic']}; "
              f"other survey {r['cross_test_pn']} + {r['cross_test_mimic']}")
    print("  (all draws in p23_equal_size_draws.csv: a within-test part with under ~10 PNe or mimics gives a noisy AUC)")

    json.dump(sp, open(out, "w"))
    print(f"\nwrote {out}  (keys added: cv_snrm, dev_snrm, eq_train_iphas, eq_train_vphas)")


if __name__ == "__main__":
    main()
