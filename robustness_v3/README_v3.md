# v3: band ablations, seeds, precision-recall / calibration (CV only, locked test untouched)

| ask | needs new Longleaf runs? | what |
|---|---|---|
| 1 Ha+r, Ha+i ablation | YES, 24 GPU runs (seed 0) | `jobs_A_ablation.txt` (2 variants x 3 archs x 4 CV folds) |
| 2 seeds for the principal models | YES, 48 GPU runs (seed 1) | `jobs_B1_seed1.txt`: seed 1 of Ha, Ha+r, Ha+i, composite. Seed 0 is the existing run (bench_v2_clean for Ha and composite, bench_v3_seeds for Ha+r/Ha+i). Seed 2 and beyond are optional, see below |
| 3 precision-recall, calibration | NO, CPU, seconds | `analyze_pr_calibration.py` on existing CV predictions |
| 4 compact objects | NO new training | PR/calibration on the compact set (same script), caliper sensitivity (below), optional rescoring with the new models (`run_v3_compact.sl`), paragraph in `compact_discussion.tex` |
| 5 fresh independent test | not now | see `ASSESSMENT_independent_test.md` (needs your decision and data pulls, no code run yet) |

Nothing here reads or scores the locked test split. `v3_common.load_predictions` refuses `split=test`, the job lists contain only `--split cv`,
and the new runs go to a separate experiment folder (`runs_bench/bench_v3_seeds`), so bench_v2_clean and its `test_access.log` are not touched.
Ablations are judged on CV only; I do not recommend spending a third look at the locked set on them.

## What the code does
* Channels (patched `bench_common.py`): `ha_r` = (Ha, r, mean(Ha, r)), `ha_i` = (Ha, i, mean(Ha, i)). The composite PNG is (R, G, B) = (Ha, r, i). The pretrained nets need 3 channels, so the
  third is the mean of the two bands rather than an all-zero channel. Everything else (crops, augmentation, recipe, folds) is identical to the main and composite runs.
* Seeds (patched `train_cls.py`, new `--seed-offset`): seed = 42 + fold + 1000 x offset. Offset 0 reproduces old runs exactly. The CV folds are fixed, so seed variation covers head initialisation,
  the inner early-stopping split, batch order and augmentation, but not a different fold partition. The seed is not in the folder name, so each seed has its own variant name (`main_s1`, `ha_r_s2` ...).
* `train_cls.py` here is the robustness_p23 version (with `--train-key`) plus `--seed-offset`, so it replaces that one too.

## Setup (once, from ~/pn_project)
    unzip robustness_v3_bundle.zip
    cp halpha_benchmark/bench_common.py halpha_benchmark/bench_common.py.bak
    cp halpha_benchmark/train_cls.py   halpha_benchmark/train_cls.py.bak
    cp robustness_v3/halpha_benchmark_updates/bench_common.py halpha_benchmark/
    cp robustness_v3/halpha_benchmark_updates/train_cls.py    halpha_benchmark/
    conda activate pndet; mkdir -p logs
Quick check on a login node (CPU, ~1 min, uses the smoke flag; confirms the new channel loads):
    python halpha_benchmark/train_cls.py --config halpha_benchmark/config_bench_v2.yaml --split cv --fold 0 --variant smoke_ha_r --seed-offset 1 --smoke --set model.arch=resnet18 data.channel=ha_r experiment=bench_v3_smoke
(then `rm -r runs_bench/bench_v3_smoke`).

## Run
Ablation first (24 runs), then seed 1 (48 runs). Each chunk is independent; the analysis works with whatever has finished.
    sbatch --array=0-23%8 --export=ALL,JOBS=robustness_v3/jobs_A_ablation.txt  robustness_v3/run_v3_array.sl
    sbatch --array=0-47%8 --export=ALL,JOBS=robustness_v3/jobs_B1_seed1.txt   robustness_v3/run_v3_array.sl   # seed 1 (2 seeds total)
Optional, only if the seed-1 spread is large: generate jobs_B2_seed2.txt with gen_jobs.py (uncomment the line) and submit with --array=0-47%8.
Cost: 72 runs in total (24 ablation + 48 seed-1), about 2.4 times the v2 array of 30. Estimate from your v2 wall time (`sacct -j <jobid> --format=JobID,Elapsed`) x 72 / 8 concurrent jobs.
Two seeds give a rough SD; a third seed (48 more runs) is only worth it if the seed-1 vs seed-0 spread is large.
A failed task is rerun alone with `--array=<n>`; a rerun overwrites its own folder.

Then (CPU): `sbatch robustness_v3/run_v3_analyze.sl`   (`SEEDS="0 1"` via `--export=ALL,SEEDS="0 1 2"` averages the PR/calibration metrics over seeds).
Can also be run right now on the existing bench_v2_clean predictions for the PR/calibration part:
    cd robustness_v3 && python analyze_pr_calibration.py --roots ../runs_bench/bench_v2_clean --out ../runs_bench/bench_v2_clean/report/prcal \
        --compact-csv ../compact_eval/predictions_compact.csv

## Expected outputs (runs_bench/bench_v3_seeds/report/)
* `seeds_seeds.txt/.csv`   per variant x architecture: pooled CV AUC per seed, mean, SD, min/max, seed-ensemble AUC, SD of fold AUCs over seeds.
* `seeds_ablation.txt/.csv/.png`   seed-mean AUC for Ha / Ha+r / Ha+i / composite per architecture and averaged over architectures, paired differences vs Ha only with 95 % object-bootstrap intervals,
  Ha+r minus Ha+i, and the share of the composite gain each band recovers (flagged as a ratio of small numbers). AUC by survey.
* `prcal.txt` + `prcal_pr.csv`, `prcal_calibration.csv`, `prcal_reliability_bins.csv`, `prcal.png`: AP and precision/recall operating points at mimic:PN = CV ratio, 1:1, 10:1, 100:1; Brier, log-loss, ECE for raw,
  temperature-scaled and Platt-scaled probabilities (calibrators are cross-fitted: each fold is scored with a calibrator fitted on the other three); with `--compact-csv`, the compact-set table using CV-fitted calibrators.

## Reading the results / cautions
* Seed SD tells you how much of a gap between models is just training noise. A band-ablation difference only counts if its bootstrap interval excludes zero AND it exceeds roughly 2x the seed SD.
* The ablation is confounded only by information content: Ha+i vs Ha+r also differ in survey depth/seeing of the i vs r frames (IPHAS i is shallower). Report as an empirical result, not a physical band ranking.
* Precision depends on the assumed mimic:PN ratio, which is an assumption, not a measurement. 100:1 rests on the top few of ~500 mimics, so its numbers are noisy (look at the intervals). Real candidate lists
  also contain objects (galaxies, stars, empty sky) that are not in this benchmark, so precision here is an upper bound for a real survey.
* Raw probabilities come from balanced training with label smoothing 0.05: expect compressed values (never near 0 or 1) and a 50:50 prior. They are scores. If T-scaling fixes the ECE, quote it as "after recalibration".
* Calibrators are fitted on CV folds. Applying them to the compact set or to a new survey assumes they transfer; the compact table shows whether they do.

## Compact set (ask 4), CPU-only extras
    # caliper sensitivity: do the matched AUCs depend on how strict the matching is?
    for c in 0.05 0.10 0.20; do python compact_eval/match_and_score.py --pred compact_eval/predictions_compact.csv --caliper-snr $c --out compact_eval/results_cal$c; done
Optional GPU rescoring with the new models: `sbatch robustness_v3/run_v3_compact.sl` after chunks A and B1 (writes compact_eval/results_v3.*).

## Tested here
Synthetic predictions (`make_synthetic_v3.py <dir>`, planted ordering Ha < Ha+r < Ha+i < composite, 3 seeds, 3 archs): seed/ablation script recovers the planted ordering; AP agrees with scikit-learn incl. weighted AP;
cross-fitted calibration reduces ECE from ~0.13 to ~0.02; compact branch runs. `select_channel` checked for the new channels; job generator output inspected.
NOT tested (no torch/data in the sandbox): the patched `train_cls.py` end to end, the .sl scripts, real-data numbers. Send me any error text.
