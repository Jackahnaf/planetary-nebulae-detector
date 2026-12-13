# Locked test set: final run (do this ONCE)

Cross-validation (what has been run so far) trains 4 models per method, each scored on its own validation fold; it is used
to compare and choose. The locked test set is a separate quarter of the sky blocks that no model has seen for training
or selection. For the paper, every model that is reported is scored on it exactly once, and nothing is changed afterwards.

**What gets scored (fixed in advance, no picking afterwards):**
* 6 CNNs: ResNet-18, ResNet-50, ConvNeXt-T, each H-alpha only (`main__*`) and on the composite (`rgb__*`).
  Each is trained once on ALL development data (inner 15% only for early stopping), then scored on the test images.
* Faster R-CNN: final model trained on all development data for the median best epoch of the 4 folds, then scored on the test
  images (the 4 fold models are scored too, to show the spread; the leaderboard uses the final model).
  PN and mimic frames only, as in the CV comparison.
* GBM baselines (metadata, acquisition, size, morphology): trained on all development data.

## Commands (Longleaf, from ~/pn_project)

```bash
cd $HOME/pn_project
unzip -o frcnn_v2_final_test_bundle.zip
cp halpha_benchmark_updates/* halpha_benchmark/

f=$(sbatch --parsable frcnn_v2/run_det_v2_train_full.sl)
d=$(sbatch --parsable --dependency=afterok:$f frcnn_v2/run_det_v2_eval_test.sl)
c=$(sbatch --parsable halpha_benchmark/run_bench_v2_test.sl)
g=$(sbatch --parsable halpha_benchmark/run_bench_v2_cam.sl)
sbatch --dependency=afterok:$d:$c:$g frcnn_v2/run_final_test_report.sl
```

`run_bench_v2_cam.sl` is the Grad-CAM analysis (12 tasks, the three H-alpha-only models on their CV folds). It uses the CV
models already trained, trains nothing and does not touch the locked test set. Its results appear as section 6 of the report.

Check at the end: `tail -n 3 "$(ls -t logs/final_test_report_*.out | head -1)"` must say `FINAL TEST REPORT DONE`; the table is
section `1c` of `runs_bench/bench_v2_clean/report/report.md`. Test accesses are logged in
`runs_bench/bench_v2_clean/test_access.log` and `runs_det/frcnn_halpha_v2_clean/test_access.log`.
If one CNN task fails, rerun only it (`sbatch --array=<n> halpha_benchmark/run_bench_v2_test.sl`), then the report job.
Do not rerun to "improve" a number: a rerun of the same model is fine, a changed setting is not.
