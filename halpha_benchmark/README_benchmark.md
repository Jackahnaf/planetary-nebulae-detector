# PN vs mimic benchmark on the H-alpha cutouts (ResNet / ConvNeXt)

Classify each labelled object in the H-alpha frames as **PN** or **mimic**, with ImageNet-pretrained ResNet-18/50
and ConvNeXt-T. The CNNs are scored on the same held-out images as the existing Faster R-CNN and as non-CNN
baselines. Every design choice below is there to make the numbers defensible in a paper.

## What the CNN sees

* **Input: the H-alpha band only** (the red channel of the composites), as one gray channel copied to 3 channels
  for the pretrained weights. The full (H-alpha, r, i) composite and a luminance image are run as ablations.
* **Object-centred crop**: a square of 2.5 x the labelled box (at least 64 px) around the object, resized to
  224 px. The object then always fills the same fraction of the input, so the classifier cannot use absolute
  size or position in the frame. Angular size is analysed afterwards as an error-analysis variable. The
  `frame` ablation feeds the whole 512 px frame instead.
* **Augmentation**: 90 deg rotations, flips (the sky has no preferred orientation), small crop scale/shift jitter
  and mild brightness/contrast/gamma. At evaluation the 8 rotations/flips are averaged.
* **Training**: AdamW, cosine schedule, label smoothing 0.05, backbone at 0.1 x the head learning rate, AMP.
  PN and mimic are sampled equally, and the mimic subtypes are sampled equally within the mimics.
  **Early stopping uses an inner validation set cut from the training part** (whole sky blocks). The held-out
  fold is never used for any choice. (The detector used its validation fold for early stopping, which is mildly
  optimistic; ours is not.)

## Rigor: splits, leakage and shortcuts

| Requirement | How it is done | File |
|---|---|---|
| Stratified CV | The detector's 4 folds: StratifiedGroupKFold on class/subtype, grouped by 5 deg sky blocks | `splits_ha.json` (reused) |
| Grouped: related observations never straddle | Objects are clustered by name, by catalogue position (< max(10", D/2), which catches a PN that is also listed as a mimic), by frame overlap > 25 %, and by pixel near-duplicates (hash of the surrounding star field, with the object blanked out). Clusters that straddle splits or carry both labels are excluded and listed. | `make_bench_splits.py` -> `audit_*.csv` |
| External test across surveys and sky | Train on VPHAS+ (south), test on IPHAS (north), and the reverse. The overlap zone l = 25-45 deg is removed. Built from dev only, so the locked test set is untouched. | `survey_to_iphas`, `survey_to_vphas` |
| How much leakage would inflate the scores | The same models on a plain image-level random split. The gap to grouped CV is the inflation. | `random_leaky` |
| Not learning the background | Background-only model: the object is replaced by sky noise. Object-only model: the surroundings are replaced by sky noise. | `data.mask=object/background` |
| Not learning position, survey or acquisition | Boosted trees on metadata (l, \|b\|, survey, pixel scale), on acquisition (survey, QC verdict, sky level/noise/star density outside the object), on size, and on hand-crafted morphology. A linear probe tests whether the survey or a defect can be decoded from the CNN embedding. | `baselines_cls.py`, report section 3 |
| Defective vs clean | Scores reported separately on QC-clean and on defective held-out frames. A model is trained on QC-clean frames only. Synthetic no-data strips, saturated blocks and seams are pasted outside the object at test time. | `train.train_filter=clean`, `eval.inject_defects` |
| Locked test | Trained on all dev data and scored once at the end. Each access is logged. | `run_bench_test.sl` |

All intervals are 95 % bootstrap over **objects**, so both crops of an object are resampled together.
Model differences are paired, computed on the same images.

## Interpretability (Grad-CAM, `gradcam_cls.py`)

Each held-out crop is split into exclusive regions:
**artifact** (detector mask from `halpha_defects.py` plus padding past the frame edge), **central** (central star
position), **boundary** (edge band of the emission mask), **shell** (the rest of the nebula), **stars** (field
stars), **diffuse** (faint extended emission outside the object) and **background**.

For each region the script reports the share of Grad-CAM attention and its enrichment (share / area,
1 = chance). Results are broken down by class and by correct vs wrong. It also runs a deletion check: if the
top-20 % CAM pixels are replaced by sky, the score should drop much more than when a random 20 % is replaced,
otherwise the maps do not reflect what the model uses. Overlays go to `cam_examples/`.

## Error analysis (`analyze_bench.py`, report section 5)

* **Hardest mimics**: per mimic type, the share called PN (Wilson CI) and the AUC of PNe vs that type.
* **Angular size**: PN recall, mimic false alarms and AUC per catalogue-diameter bin. Mimics are counted only
  where the catalogue gives a real size (`diam_source = catalog`).
* **Faint objects**: the same by H-alpha snr quartile (`detectability_halpha.py`).
* **Compact PNe vs stellar mimics**: AUC of compact (< 5") PNe vs symbiotic + post-AGB stars, compared with
  extended PNe and with other mimics, and the miss rates. The per-type model (`train.task=subtype`) shows which
  class misclassified compact PNe are sent to.
* **Adjusted effects**: logistic regression of mistakes on log diameter, log snr, survey and defect.
* **PN vs H II morphology**: 11 interpretable H-alpha indices (ring index, edge sharpness, point asymmetry,
  outer diffuse emission, concentration, central peak, axis ratio, Gini, clumpiness, filling, peak snr). For
  each: its AUC, the class medians, and its correlation with the CNN score. A morphology-only classifier is
  compared with the CNN.
* **What makes hard mimics PN-like**: for each mimic type, the indices on which its false alarms move toward the
  PNe.

## Run order (Longleaf)

Copy this folder's files into the folder that holds `pn_dataset_ha/`, `mimic_dataset_ha/`, `pndet_common.py`,
`halpha_defects.py` and `splits_ha.json`. Then:

```bash
conda activate pndet && export TORCH_HOME=$PWD/torch_cache && python prepare_weights_bench.py   # login node, once (~0.35 GB; keep it out of ~/.cache, home quota)
sbatch run_bench_setup.sl          # CPU: audit + splits_bench.json + baselines (+ detector scores if present)
sbatch run_bench_smoke.sl          # GPU 45 min: synthetic chain + 2-epoch real-data run + CAM. Read the log first.
sbatch run_bench_array.sl          # 64 GPU runs (bench_jobs.txt), 8 at a time
sbatch run_bench_cam.sl            # Grad-CAM on all CV held-out images, ResNet-50 + ConvNeXt-T
sbatch run_bench_analyze.sl        # -> runs_bench/bench_v1/report/report.md, tables/, figures/
# only at the very end, once:
sbatch run_bench_test.sl
```

Inputs it uses if present: `qc_report_*.csv` (from `qc_halpha_images.py` dry run; needed for the clean/defective
split), `detectability_ha.csv`, `fetch_log_shard*.csv` (survey per frame; otherwise the footprint rule),
`mimic_catalog_ha.csv` (diameter source), and `runs/frcnn_halpha_v1/cv_eval/predictions_fold*.json` (the
detector; run `python evaluate.py --split cv --config config_halpha.yaml` first).

`make_synthetic_bench.py` builds a fake dataset in the same format. The whole chain was tested on it on CPU:
splits and audit (a planted duplicate was caught), training of all variants, Grad-CAM, baselines, a mock
detector and the report. **Nothing has run on the real images yet.**

## Experiment matrix (`bench_jobs.txt`, 64 runs)

| Group | Runs |
|---|---|
| Main | ResNet-18, ResNet-50, ConvNeXt-T x 4 CV folds |
| External survey test | ResNet-50, ConvNeXt-T x 2 directions |
| Leakage control | ResNet-50, ConvNeXt-T on the random image split x 4 folds |
| Shortcut controls | background-only and object-only, ResNet-50 and ConvNeXt-T x 4 folds |
| Defect ablation | trained on QC-clean frames only, ResNet-50 and ConvNeXt-T x 4 folds |
| Input ablations | composite RGB, whole frame, ResNet-50 from scratch |
| Confusion analysis | ConvNeXt-T with one class per mimic type |
