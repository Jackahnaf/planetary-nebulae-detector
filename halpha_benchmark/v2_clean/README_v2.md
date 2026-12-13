# Benchmark v2: rerun on the cleaned H-alpha dataset

bench_v1 was trained and scored on frames that included defective cutouts. 355 frames that could not be re-fetched
were dropped (6,955 clean frames remain), so every v1 number is replaced by this rerun. v1 files are kept,
not overwritten: v2 has its own config, splits file and run folder.

| | v1 (defective) | v2 (clean) |
|---|---|---|
| config | config_bench.yaml | config_bench_v2.yaml |
| benchmark splits + audit | splits_bench.json | splits_bench_v2.json (+ new audit_*.csv; old ones moved to audit_v1_<date>/) |
| H-alpha snr | detectability_ha.csv | detectability_ha_v2.csv (re-measured, re-fetched frames have new pixels) |
| baseline feature cache | features.csv | moved to features_v1_defective_<date>.csv, rebuilt |
| runs | runs_bench/bench_v1/ | runs_bench/bench_v2_clean/ |
| Faster R-CNN comparison | frcnn_halpha_v1 | off until the detector is retrained on clean frames |

**Splits.** The detector's splits_ha.json (locked test set + 4 grouped CV folds) is kept, so the locked test set
does not change; the dropped frames simply fall out of it. make_bench_splits.py then re-runs the full leakage audit
(names, catalogue duplicates, frame overlap, pixel near-duplicates) on the clean frames and rebuilds the
survey hold-out and random split.

**Runs (30, bench_jobs_v2.txt).** All H-alpha-only unless marked:

| Tasks | What |
|---|---|
| 0-11 | ResNet-18, ResNet-50, ConvNeXt-T, H-alpha only, 4 grouped CV folds |
| 12-17 | same 3 models, H-alpha only, external survey test (VPHAS+ -> IPHAS and IPHAS -> VPHAS+) |
| 18-29 | same 3 models on the full (H-alpha, r, i) composite, 4 folds: the reference for "how much does H-alpha alone give" |

Not in v2 yet (later steps): background/object-only and random-split controls, Grad-CAM, the detector leaderboard.
The clean-only training ablation no longer applies (every frame is clean).

## Commands (Longleaf, from ~/pn_project)

```bash
cd $HOME/pn_project
# 1. copy the v2 files next to the benchmark code (nothing in v1 is overwritten)
cp v2_clean/* halpha_benchmark/          # or wherever you uploaded this folder

# 2. pre-flight check on the login node (read-only, ~1 min)
conda activate pndet
python halpha_benchmark/check_clean_inputs.py --config halpha_benchmark/config_bench_v2.yaml
#    must end with PREFLIGHT OK (warnings about features.csv or old caches are expected; the setup job handles them).

# 3. CPU setup, then the 30 GPU runs, then the report, chained
s=$(sbatch --parsable halpha_benchmark/run_bench_v2_setup.sl)
a=$(sbatch --parsable --dependency=afterok:$s halpha_benchmark/run_bench_v2_array.sl)
sbatch --dependency=afterany:$a halpha_benchmark/run_bench_v2_analyze.sl
```

## Checking the results

1. **Setup** (`logs/bench2_setup_<id>.out`): `PREFLIGHT OK`, then roughly 2,990 PN objects / 2,360 mimics, all QC
   verdicts `ok`, the frames lost per partition, `audit: N clusters excluded` (look at audit_excluded_clusters.csv
   if N is large), `leakage checks passed for cv / survey / test`, and `SETUP V2 DONE` at the end.
2. **GPU runs**: `squeue -u $USER` while running; afterwards
   `sacct -j <array id> --format=JobID,State,Elapsed,MaxRSS` should show 30 COMPLETED. Rerun a failed one alone with
   `sbatch --array=<task> halpha_benchmark/run_bench_v2_array.sl`, then rerun only the analyze job.
3. **Quick table** before the report: `python halpha_benchmark/quick_summary.py` (AUC per fold, mean AUC, balanced
   accuracy, PN recall at 5 % mimic false-positive rate, best epoch). Watch for a fold far below the others, or a
   best epoch of 0-1 (the run stopped learning early).
4. **Report**: `runs_bench/bench_v2_clean/report/report.md`. Section 1 is the leaderboard with bootstrap CIs and
   paired model differences (main__* = H-alpha only, rgb__* = composite); section 2 the survey transfer; section 5
   the error analysis. Send report.md and the quick_summary output back for the write-up and the v1 vs v2 comparison.
