# PN vs mimic vs background detection (Faster R-CNN)

Detect planetary nebulae (PNe) in survey cutouts, classify each detection as **PN** or **mimic**, and keep
**false PN candidates per square degree (FP/deg²)** low.

Classes: `pn` (label 1), `mimic` (label 2), background (no box). Model: torchvision Faster R-CNN,
ResNet-50 FPN v2, COCO-pretrained, 3-way box classifier.

## 0. What is in this folder

| file | purpose |
|---|---|
| `config.yaml` | every setting (paths, model, training, augmentation, evaluation) |
| `make_splits.py` | locked test set + 4 cross-validation folds, with leakage checks |
| `metadata_baseline.py` | shortcut check: can the class be guessed without looking at a nebula? |
| `train.py` | training (per fold / final model), checkpoints, resume, early stopping |
| `evaluate.py` | cross-validation pooling, test set, FP/deg², PR curves, confusion matrix, example images |
| `predict.py` | run a trained model on new images |
| `pndet_*.py` | shared code (data, metrics, torch model, reports) |
| `tests_pndet.py`, `test_report_pipeline.py` | self-checks that need no GPU/PyTorch |
| `run_*.sl` | Slurm jobs for Longleaf |
| `inspect_dataset.py` | dataset report (already run; kept for re-checks) |

The dataset folders (`pn_dataset`, `mimic_dataset`, `negative_dataset`) stay where they are; set their names in
`config.yaml → paths.folders`. Run everything from the folder that contains them.

## 1. Install (once, on Longleaf)

```bash
module add anaconda/2024.02
conda create -n pndet python=3.11 -y          # if your home quota is small, use: conda create -p /path/in/your/work/space/pndet ...
eval "$(conda shell.bash hook)"; conda activate pndet
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
python prepare_weights.py                      # downloads the pretrained weights (login node has internet)
```
Check the self-tests: `python tests_pndet.py && python test_report_pipeline.py` (CPU, seconds).
If `torch.cuda.is_available()` is False inside a GPU job, the CUDA build of PyTorch does not match the node: tell me.

## 2. Prepare

```bash
python make_splits.py            # writes splits.json; prints counts per split; asserts no leakage
python metadata_baseline.py      # shortcut check (see section 5)
```
`splits.json` is created once and must never change (the script refuses to overwrite it without `--force`).

## 3. Train and validate

```bash
mkdir -p logs
sbatch run_smoke.sl              # 2-epoch dry run of the whole pipeline: read logs/smoke_*.out first!
sbatch run_train_cv.sl           # 4 folds in parallel (GPU array job)
sbatch run_eval_cv.sl            # pool the 4 validation folds, write reports, save the operating threshold
```
Each fold trains until the validation metric (`train.select_metric`, default PN average precision) stops improving
for `train.patience` epochs; `best.pt` is that checkpoint. Look at `runs/<experiment>/cv_eval/summary.txt`,
the plots, and `examples/`. Tune `config.yaml` and repeat — **using validation data only**.

Then train the final model on all non-test data for the number of epochs the folds found best:
```bash
sbatch run_train_full.sl
```

## 4. Final test (once)

```bash
sbatch run_eval_test.sl          # = python evaluate.py --split test --final
```
The test set is scored with the threshold saved by the CV step, for each fold model and the final model, so you get a
spread, not one lucky number. Each access is logged in `runs/<experiment>/test_access.log`. Do not tune on these results.

## 5. How FP/deg² is computed (and what it can and cannot tell you)

* **Area** is the real sky footprint of the frames: each frame is (`fov_arcsec`/3600)² deg²; the two crops of one object
  overlap, so the overlap is subtracted. It is *not* images × constant.
* **A false PN candidate** is any PN-class detection above the threshold that does not match a labelled PN
  (IoU ≥ `eval.match_iou`). The report splits them into: duplicate, on a known mimic, on unlabelled sky.
* **One label per object:** class-agnostic NMS keeps only the best-scoring class per object, so a mimic that the model
  scores 0.7 mimic / 0.4 PN counts as a mimic call, not as a PN candidate.
* **Which sky is counted** matters, so the report gives several: `negatives` (empty + star-field frames; cleanest),
  `negatives_plane` (|b| < 10°, closest to where PNe are searched), `all_standard_scale` (every frame ≤ 300″ across,
  which is nearly all of them), and `all`. Frames far larger than 256″ are a different pixel scale; don't mix them into a headline.
* **Resolution:** with only a few square degrees of negatives in the test set, one false positive is worth ~0.2 FP/deg²
  (the report prints this). Bootstrap 95 % intervals are resampled by object group.
* **Caveat:** each frame labels only its own target. A real, unlabelled PN or mimic elsewhere in a frame becomes a "false
  positive". Counts on the negative frames are the least affected.
* **Caveat:** FP/deg² on random cutouts is not a survey rate. Before claiming a survey-level number, run the model over a
  contiguous patch of sky (`predict.py` reports candidates per deg² for a folder of tiles) and check the candidates.

## 6. Design decisions

* **Splits on sky blocks** (5° in Galactic l,b), stratified by class/subtype, so no object, crop pair, or neighbouring
  field is shared between train, validation, and test. Both crops of an object share one block by construction.
* **Greyscale everywhere** (`data.grayscale`): ~95-99 % of your images are DSS greyscale; the few Legacy colour images
  were mostly mimics, a ready-made shortcut. Converting all images removes it.
* **Pixel scale** is fixed at about 0.5″/px for ≥ 75 % of frames (256″ across), so scale augmentation is off and the
  same tiling can be used for deployment.
* **Augmentation:** flips and 90° rotations (exact for boxes, no preferred orientation on the sky) and only mild
  brightness/contrast/gamma jitter; no hue changes, no crops that could cut the object off.
* **Class imbalance:** classes are near 1:1:0.4 by image count; `sampler.class_weights`/`subtype_weights` re-weight
  sampling (e.g. down-weight the easy galaxy mimics). `evaluate.py` writes `hard_images.txt` (images with false PN
  candidates); point `sampler.hard_list` at it to draw them more often in a second training pass.
* **Images are upscaled to 800 px** (`model.min_size`) so a 23-px object is large enough for the FPN's strides.
* **Matching IoU 0.1** (the paper used 0.01) because many boxes are loose; AP is also reported at 0.01 and 0.5.

## 7. Known limitations of the data (from `dataset_report.json`)

* **Latitude shortcut:** PNe sit in the plane (median |b| 3.7°, 88 % below 10°), mimics are 44 % in-plane, empty-sky negatives
  are high-latitude. A model can partly learn star density. Use `metadata_baseline.py`, the in-plane breakdowns, and `negatives_plane`.
* **Mimics are mostly SIMBAD types** (galaxies, H II regions, reflection nebulae, SNRs, symbiotic and post-AGB stars);
  only 62 objects (124 images) are HASH-rejected PNe. Read the per-type table; with so few HASH-rejected objects, use the pooled CV
  numbers for them, not the test split.
* **Mimic box sizes** were partly sampled from the PN size distribution, so mimic localisation is not meaningful; mimic
  classification is.
* **Broadband images:** the paper used Hα. Broadband DSS discriminates PNe from H II regions much less well, so absolute numbers
  are not comparable with the paper.
* **Large frames:** a few huge frames (large PNe) dominate the summed sky area; the `all_standard_scale` subset removes them.

## 8. Suggested next experiments

1. Ablate grayscale / percentile stretch / `min_size` / anchor sizes, using CV validation only.
2. Hard-negative pass: train, run `evaluate.py --split train --fold K`, feed `hard_images.txt` back via `sampler.hard_list`.
3. Two-stage pipeline: class-agnostic "object" detector, then a crop classifier (PN / mimic / background) with context;
   compare FP/deg² at equal recall.
4. Add narrowband Hα cutouts (IPHAS / VPHAS+, as in the paper) where they exist; this is the physical difference between PNe and most mimics.
5. Deployment-style test on a contiguous sky patch, cross-matched with HASH, to estimate the real candidate rate.
6. Temporal hold-out: score only PNe discovered after a cutoff date (needs HASH discovery dates).

## 9. Inference on new data
```bash
python predict.py --checkpoint runs/<experiment>/full/best.pt --images my_tiles/ --fov-arcsec 256 \
                  --threshold $(python -c "import json;print(json.load(open('runs/<experiment>/threshold.json'))['threshold'])") \
                  --out predictions --viz
```
Tiles must match the training data: 512×512, 256″ across (~0.5″/px), DSS red plates.
