#!/bin/bash
#SBATCH --job-name=ha_images
#SBATCH --partition=general
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4g
#SBATCH -t 16:00:00
#SBATCH --array=0-7
#SBATCH --output=logs/ha_images_%A_%a.out

# Step 1 of 2 for the H-alpha datasets: true PNe -> pn_dataset_ha/, mimics -> mimic_dataset_ha/.
# Needs hash_true_pne.csv and mimic_catalog_ha.csv (see README section 10; the catalog is built by hand first).
# Each image is three requests (H-alpha, r, i). If a task is cut off, resubmit: finished images are skipped.
#
# DEFECT-AWARE (halpha_fix): defective frames (no-data strips, fill, clipped rectangles, background seams) are not
# saved; the frame is moved off the defect / tried on the other survey / re-drawn instead (see README_halpha_fix.md).
# halpha_defects.py must sit next to the scripts. Per-image attempts: <out>/fetch_log_shard<N>.csv.
# Time limit raised 12 -> 16 h because recovered frames cost extra requests (only the defective ~1 in 5).
#
# To REPAIR an existing dataset: python qc_halpha_images.py --apply   (sets defective frames aside), then submit
# this job as usual; it re-creates exactly the frames that are missing, under the same file names.
#
# Submit the negatives job AFTER this one finishes (it copies the zoom levels of these images):
#   jid=$(sbatch --parsable run_halpha_images.sl); sbatch --dependency=afterok:$jid run_halpha_negatives.sl
#
# Optional extras (add to both python lines below):
#   --moc-dir mocs          skip requests the survey cannot cover (python ha_fetch_selftest.py --download-mocs mocs; pip install mocpy)
#   --fetch-format fits     exact no-data masks; only if ha_fetch_selftest.py printed "FITS OK"

module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet
mkdir -p logs

python build_pn_dataset_halpha.py \
    --catalog hash_true_pne.csv --out pn_dataset_ha \
    --source halpha --min-fov-arcsec 134 --min-diam-arcsec 6 --per-pn 2 --delay 0.3 \
    --class-id 0 --class-name pn \
    --max-shifts 3 --max-redraws 3 --max-frames-per-target 12 \
    --shard "$SLURM_ARRAY_TASK_ID" --num-shards 8

python build_mimic_dataset_halpha.py \
    --catalog mimic_catalog_ha.csv --out mimic_dataset_ha \
    --source halpha --min-fov-arcsec 134 --min-diam-arcsec 6 --delay 0.3 \
    --max-shifts 3 --max-redraws 3 --max-frames-per-target 12 \
    --shard "$SLURM_ARRAY_TASK_ID" --num-shards 8
