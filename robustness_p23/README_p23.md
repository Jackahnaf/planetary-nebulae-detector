# Problems 2 (brightness) and 3 (equal-size cross-survey), code only

**Problem 2.** PNe are brighter than most mimics (72 % of mimic images sit in the faintest PN S/N quartile). Does the network
use brightness? Three checks:
  A. no training: re-score the predictions that already exist on 1:1 S/N-matched PN/mimic sets, and inside S/N quartiles
     (match_and_score.py, brightness_report.py). This answers most of the question for free.
  B. retraining on S/N-matched training sets (split `cv_snrm`, `dev_snrm`): if the AUC barely moves, brightness was not needed.
  C. the "S/N-only" AUC and the SMD (balance) column tell you whether the matching worked.
**Problem 3.** The old transfer test trained the two directions on different amounts of data. `eq_train_iphas` / `eq_train_vphas`
cut both surveys to exactly the same number of PNe and mimics (5 random draws) and test each model on the other survey and on
its own held-out part, so the survey effect is separated from the training-size effect.

## What was tested
Tested here on synthetic data (python robustness_p23/test_p23.py -> SELF-TEST OK): equal-size and S/N-matched split builders
(no train/test cluster overlap, equal sizes, S/N balance SMD +1.5 -> +0.01), the collector, matched scoring, quartile AUCs and
the equal-size analysis (it recovers a planted direction asymmetry). NOT tested (no data/torch here): make_p23_splits.py on the
real records, the patched train_cls.py, and the .sl scripts. Send me any error text and I will fix it.

## Setup (once, from ~/pn_project)
1. unzip so the folder is ~/pn_project/robustness_p23/
2. cp halpha_benchmark/train_cls.py halpha_benchmark/train_cls.py.bak
   cp robustness_p23/halpha_benchmark_updates/train_cls.py halpha_benchmark/train_cls.py
   (the only changes: any split key is allowed, `--train-key` for the final test run; old commands behave the same)
3. conda activate pndet; mkdir -p logs

## Run
Step 1, CPU (about 10 min). Builds splits_bench_v2_p23.json and does check A on the existing predictions:
  sbatch robustness_p23/run_p23_setup.sl
Read robustness_p23/rescore_existing.txt, brightness.txt and the log.  Look at the printed split sizes before going on.

Step 2, GPU, after step 1 finished (the two arrays can run together):
  sbatch --array=0-29%8 --export=ALL,JOBS=robustness_p23/bench_jobs_p3_eq.txt      robustness_p23/run_p23_array.sl
  sbatch --array=0-23%8 --export=ALL,JOBS=robustness_p23/bench_jobs_p2_snrm_cv.txt robustness_p23/run_p23_array.sl

Step 3, CPU, after step 2:  sbatch robustness_p23/run_p23_analyze.sl
Results: robustness_p23/eq_survey.txt, rescore_snrm.txt, brightness_snrm.txt (+ .csv).

The locked-test runs (bench_jobs_p2_snrm_test.txt, 6 runs with `--split test --train-key dev_snrm`) are NOT part of the above: use them
once, at the very end, with the same array script. Training logs, per-fold predictions: runs_bench/bench_v2_eq/ and bench_v2_snrm/.

## Reading the results
- rescore_existing.txt: AUC "all" vs "snr_matched". Drop < ~0.03 and S/N-only AUC ~0.5 after matching: brightness is not what separates
  the classes. A big drop: report the matched AUC as the headline.
- brightness.txt: AUC inside each S/N quartile; the faintest quartile holds most mimics.
- rescore_snrm.txt vs rescore_existing.txt: retrained-on-matched vs original models, same matched evaluation.
- eq_survey.txt: if cross(V->I) - cross(I->V) is ~0 at equal size, the old asymmetry was training size; a gap between "within" and
  "cross" AUC that remains is the genuine survey shift.
Caveats to keep in the paper: S/N-matching drops unmatched (mostly bright) PNe; mimic sizes are mostly sampled so size-matching
adds little; equal-size draws share images, so their SD is a spread, not a confidence interval.
