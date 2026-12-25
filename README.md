# Planetary nebula detection and PN-vs-mimic classification

Code for finding planetary nebulae (PNe) in IPHAS and VPHAS+ H-alpha survey cutouts, and for separating true PNe
from **mimics**: compact HII regions, knots and other emission objects that look like PNe. The main question is how
well a model can tell PNe from mimics, and how false positives per square degree (FP/deg²) behave when the model
runs over the sky.

Data (FITS/JPEG cutouts, the HASH and survey catalogues, trained weights) is **not** in this repository. The
scripts expect the data folders described below to sit next to them on Longleaf.

## Status at a glance

| Part | Folder | Status |
|---|---|---|
| H-alpha defect fix and fetch/QC | `halpha_fix/` | Delivered. QC run on real frames; 355 unrecoverable frames dropped, 6,955 clean frames remain. Live hips2fits behaviour was not tested from the sandbox. |
| Dataset build (PN, mimic, background) | `pipeline/`, `detection/` | Delivered; used for the runs below. |
| PN vs mimic benchmark (CNNs) | `halpha_benchmark/` (v1, v2_clean) | v2 (clean data) run on Longleaf. Report and paper tables are in `paper_draft2/`. |
| Faster R-CNN detector | `frcnn_v2/` | Retrained on clean frames, PN + mimic only (no star-field negatives). Locked test run done. |
| Robustness checks | `robustness_p23/`, `robustness_v3/` | Code delivered. Run status not confirmed here; see each folder's README. |
| Compact PNe and harder mimics | `compact_eval/` | Code tested on synthetic data only. Not yet run on real data. |
| Paper | `paper_draft2/` (current), `paper/` (earlier) | Benchmark paper, **draft 2**. |
| PN candidate search (Cygnus test field) | `pn_search/` | **Untested on real data.** Outputs are candidates only; spectroscopy is needed to confirm any PN. |

## Pipeline order

1. **Fetch and QC of H-alpha frames** (`halpha_fix/`). Frames come from the CDS hips2fits HiPS mosaics of IPHAS DR2
   and VPHAS+ DR4. `halpha_defects.py` finds nodata, fill, clipped-patch and seam defects. `qc_halpha_images.py`
   writes a per-category report, and `--apply` moves defective frames aside. Builders then re-fetch or shift the
   placement rather than drop the object. `ha_fetch_selftest.py` checks the fetch path.
2. **Dataset build** (`pipeline/`, `detection/`). `make_mimic_catalog*.py` builds the mimic catalogue,
   `build_pn_dataset*.py` and `build_mimic_dataset_halpha.py` cut the image tiles, and `make_negatives_halpha.py`
   builds background tiles from star fields. `detection/make_splits.py` makes the locked test set and CV folds,
   with leakage checks. `detection/metadata_baseline.py` checks whether the class can be guessed without looking at
   the nebula.
3. **Benchmark** (`halpha_benchmark/`). ImageNet ResNet-18/50 and ConvNeXt-T, trained on an object-centred H-alpha
   crop, compared with the detector and with metadata, acquisition, size and morphology baselines. Start with
   `halpha_benchmark/v2_clean/README_v2.md` for the current run. Grad-CAM and the leaderboard are in
   `halpha_benchmark/gradcam_cls.py` and `analyze_bench.py`.
4. **Detector** (`detection/`, `frcnn_v2/`). Faster R-CNN (ResNet-50 FPN v2, COCO-pretrained) with a 3-way box
   classifier (PN, mimic, background). `frcnn_v2/` is the retrain on the clean frames that the benchmark compares
   against. See `frcnn_v2/frcnn_v2/README_frcnn_v2.md`.
5. **Compact eval** (`compact_eval/`). Tests the trained models on 2 to 6 arcsec PNe and S/N-matched mimics,
   without retraining. See `compact_eval/README_compact.md`.
6. **Candidate search** (`pn_search/`). Scans a sky field with the trained models, combines three model families by
   consensus, and sets thresholds from the locked-test predictions. See `pn_search/README_search.md`.

Robustness checks (`robustness_p23/`: brightness and equal-size survey transfer; `robustness_v3/`: H-alpha ablations,
seeds, precision-recall and calibration) use the same benchmark code and do not touch the locked test split.

## Folder layout

| Folder | Contents |
|---|---|
| `detection/` | Faster R-CNN detector code: config, splits, training, evaluation, metrics, shared `pndet_*` modules, tests, Slurm scripts. |
| `pipeline/` | H-alpha dataset builders, mimic catalogue scripts, negatives, QC, `config_halpha.yaml`, Slurm array scripts. |
| `data/` | Small catalogue tables (HASH true-PN list). |
| `halpha_fix/` | Defect detector, defect-aware fetch/QC and builders, raw frame fetch (`band_fix_20261205/`), `v3/`. |
| `halpha_benchmark/` | CNN benchmark code. `v2_clean/` holds the rerun on cleaned frames. |
| `frcnn_v2/` | Faster R-CNN retrain on cleaned frames, and the benchmark updates (`halpha_benchmark_updates/`). |
| `compact_eval/` | Compact-PN and matched-mimic evaluation. |
| `pn_search/` | Sky search for PN candidates (Cygnus test field). |
| `robustness_p23/` | Brightness and equal-size cross-survey checks. |
| `robustness_v3/` | H-alpha band ablations, extra seeds, PR and calibration analysis. |
| `paper/`, `paper_draft2/` | LaTeX sources of the benchmark paper. `paper_draft2/` is current. |

## Running on Longleaf (outline)

The scripts were written for the Longleaf Slurm cluster and assume this layout:

```bash
module add anaconda/2024.02
conda activate pndet            # environment with torch, torchvision, astropy, pyyaml, sklearn
cd $HOME/pn_project             # the scripts default to this folder (override with PROJ= or BENCH_DIR=)
mkdir -p logs
sbatch run_smoke.sl             # short end-to-end check first
```

Typical sequence for the detector: `make_splits.py`, then the training array (`run_train_cv.sl`), then
`run_eval_cv.sl`, and only then the locked test (`run_eval_test.sl`). Chain Slurm jobs with
`sbatch --dependency=afterok:<jobid>`. GPU jobs use the `a100-gpu` partition with QOS `gpu_access`.

Check the Slurm logs in `logs/`. Several earlier runs lost their logs because the folder did not exist at submit time.

Notes:

- The locked test split is for final evaluation only. The v3 notes advise against scoring it for ablations; use the CV folds for model choice.
- Some Slurm scripts still need the `*_setup.sl` job to run first. Each folder's README says which.
- The CNNs never saw empty sky. Their behaviour on background is checked with the background-only control (`bgonly`).
  In the detector check, that control reached AUC 0.78, which points to a background shortcut.

## Known limits

- The benchmark uses H-alpha crops of labelled objects. It is a classifier benchmark, not a full-sky detector.
- Spectroscopic confirmation is not in this repository and is needed before any new PN is claimed.
- Cross-matches to SDSS, LAMOST and HASH were not run here.

## Tests

Several folders include self-tests that need no GPU (`detection/tests_pndet.py`, `frcnn_v2/frcnn_v2/tests_pndet.py`,
`compact_eval/test_match_and_score.py`, `pn_search/test_search_pipeline.py`, `robustness_p23/test_p23.py`).
Run them from the folder they sit in.
