# Problem 1: compact PNe and harder mimics (no retraining)

Question: do the trained models still separate PNe from mimics when the PNe are small (2-6 arcsec, like the mimics) and
when the two classes are matched in H-alpha brightness (S/N)? The paper's PNe are all >= 6 arcsec.

Tested here (sandbox, synthetic data): match_and_score.py (self-test passes), make_compact_catalogs.py `pn`
(370 HASH PNe of 2-6 arcsec inside the survey footprint). NOT tested (no torch/data here): `mimics` mode, the builders
with these settings, predict_compact.py, the .sl scripts. Send me any error text and I will fix it.

Run from ~/pn_project, after `conda activate pndet`, with this folder copied to ~/pn_project/compact_eval/.
Copy the .sl files to ~/pn_project too (or call them as compact_eval/run_*.sl).

## Step 1 (login node, a minute)
python compact_eval/make_compact_catalogs.py pn --hash hash_true_pne.csv --min 2 --max 6 --exclude-positions mimic_catalog_ha.csv --out pn_compact_catalog.csv
python make_mimic_catalog_halpha.py --pn-catalog hash_true_pne.csv --hash-rejected hash_rejected_pne.csv --min-diam-arcsec 2 --max-diam-arcsec 6 --total 800 --hash-fraction 0.3 --out mimic_catalog_compact.csv
python compact_eval/make_compact_catalogs.py mimics --catalog mimic_catalog_compact.csv --against mimic_catalog_ha.csv --out mimic_catalog_compact_clean.csv

## Steps 2-4 (chained)
mkdir -p logs
J1=$(sbatch --parsable compact_eval/run_compact_build.sl)
J2=$(sbatch --parsable --dependency=afterok:$J1 compact_eval/run_compact_detect.sl)
J3=$(sbatch --parsable --dependency=afterok:$J2 compact_eval/run_compact_predict.sl)
squeue -u $USER

Results: compact_eval/results.txt (+ .csv, .pdf). If the build is cut off, resubmit step 2; finished images are skipped.

## Reading the result
- AUC after S/N matching close to the paper's (drop under about 0.03): the headline survives.
- Drop of 0.05-0.15: the old numbers were partly brightness/size; report the matched number as the main result.
- S/N-only baseline near 0.5 after matching and SMD under 0.1 means the matching worked; if not, the result is not trustworthy.
