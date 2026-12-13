# Faster R-CNN retrain on the cleaned H-alpha frames (frcnn_halpha_v2_clean)

The old detector (frcnn_halpha_v1) was trained with the 355 defective frames, so it is not compared with the v2 CNNs.
This retrains it on the 6,955 clean frames, on exactly the CNN benchmark's folds, and adds it to the v2 report.

## What is in the bundle

| file | what |
|---|---|
| `frcnn_v2/config_halpha_v2.yaml` | same model / training / evaluation settings as v1; only paths and the experiment name change |
| `frcnn_v2/make_det_splits_v2.py` | `splits_ha.json` minus the dropped frames -> `splits_ha_v2_clean.json`, with checks (below) |
| `frcnn_v2/train.py`, `evaluate.py`, `pndet_*.py` | detector code. Changes: predictions now store the image name; clear error on a stale splits file; `done.json` when a fold finishes |
| `frcnn_v2/run_det_v2_*.sl` | setup (CPU), 4 training folds (GPU array), CV evaluation (GPU), benchmark update (CPU); full model + locked test for later |
| `halpha_benchmark_updates/` | `baselines_cls.py` (`--detector-only`, image-by-image matching), `analyze_bench.py` (new section 1b), `config_bench_v2.yaml` (comparison ON) |

## Which split is used

`splits_ha.json` (the original detector split, with the star-field negatives) is not on Longleaf. The setup job therefore runs with `--pn-mimic-only`: the detector trains and is scored on **PN and mimic frames only**, using the CNN benchmark's exact folds and locked test set (`splits_bench_v2.json`). The star-field negatives are not used, which differs from v1. If you find `splits_ha.json`, copy it to `~/pn_project` and rerun setup without the flag; the setup script uses that file when it exists.

## Fold and test-set rules (checked by the setup job, which refuses to write anything if one fails)

* Nothing is re-drawn: every frame keeps its partition from `splits_ha.json`. The locked test set only loses dropped frames.
* Frames the benchmark leakage audit excluded are removed from the detector's training and validation folds too, exactly as in the CNN runs.
* The PN and mimic frames of each fold (train and validation) must be identical to `splits_bench_v2.json`.
* No frame may be flagged defective in the current `qc_report_*.csv`.
* The benchmark refuses detector scores unless every held-out CNN image has one and the fold models were trained on `splits_ha_v2_clean.json`.

## Commands (Longleaf, from ~/pn_project)

Upload `frcnn_v2_bundle.zip` to `$HOME/pn_project`, then:

```bash
cd $HOME/pn_project
unzip -o frcnn_v2_bundle.zip

# back up the 3 benchmark files that get replaced, then copy the new ones in
mkdir -p halpha_benchmark/backup_before_det
cp halpha_benchmark/baselines_cls.py halpha_benchmark/analyze_bench.py halpha_benchmark/config_bench_v2.yaml halpha_benchmark/backup_before_det/
cp halpha_benchmark_updates/* halpha_benchmark/

# one time, on the login node: COCO starting weights into torch_cache (about 170 MB)
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet
TORCH_HOME=$PWD/torch_cache python frcnn_v2/prepare_weights.py --config frcnn_v2/config_halpha_v2.yaml

# submit the whole chain (each step starts only if the previous one succeeded)
mkdir -p logs
s=$(sbatch --parsable frcnn_v2/run_det_v2_setup.sl)
t=$(sbatch --parsable --dependency=afterok:$s frcnn_v2/run_det_v2_train_cv.sl)
e=$(sbatch --parsable --dependency=afterok:$t frcnn_v2/run_det_v2_eval_cv.sl)
b=$(sbatch --parsable --dependency=afterok:$e frcnn_v2/run_det_v2_bench.sl)
echo "setup $s  train $t  eval $e  bench $b"
```

Outputs go to `runs_det/`, a link to your scratch space (next to where `runs_bench` points), not home.

## While it runs

* `squeue -u $USER` shows the jobs. Steps waiting on an earlier one show `(Dependency)`.
* After a few minutes, `tail -25 logs/det2_setup_*.out` must end with `DET SPLITS V2 OK`. If it shows `PROBLEMS`, send me that log.
* If a training fold fails or hits the time limit, resubmit only that fold (it resumes from its last checkpoint), then the rest of the chain:
  ```bash
  t=$(sbatch --parsable --array=2 frcnn_v2/run_det_v2_train_cv.sl)          # 2 = the fold that failed
  e=$(sbatch --parsable --dependency=afterok:$t frcnn_v2/run_det_v2_eval_cv.sl)
  sbatch --dependency=afterok:$e frcnn_v2/run_det_v2_bench.sl
  ```

## What to send back

```bash
tail -25 logs/det2_setup_*.out
for k in 0 1 2 3; do cat runs_det/frcnn_halpha_v2_clean/fold$k/best.json; echo; done
cat runs_det/frcnn_halpha_v2_clean/cv_eval/summary.txt
tail -5 logs/det2_bench_*.out
```
and the file `runs_bench/bench_v2_clean/report/report.md` (the detector is in section 1 as `detector__frcnn`, and section 1b compares it with each CNN on the same images).

## Later, not now

The locked test set is touched once, at the end, together with the CNNs' final test run:
`sbatch frcnn_v2/run_det_v2_train_full.sl`, then `sbatch frcnn_v2/run_det_v2_eval_test.sl`, then rerun `run_det_v2_bench.sl` (it also adds the detector's test-set scores).

## Reading the comparison

The detector sees the whole 512 px (H-alpha, r, i) composite and must also find the object. Its per-object score is its best
PN-class score on a box overlapping the labelled one (0 if it put no box there). So `rgb__*` CNNs are the like-for-like input
comparison and `main__*` the H-alpha-only one. The detector also trains on the star-field negatives, which the CNNs do not use.
