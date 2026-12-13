#!/bin/bash
#SBATCH --job-name=ha_images
#SBATCH --partition=general
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4g
#SBATCH -t 12:00:00
#SBATCH --array=0-7
#SBATCH --output=logs/ha_images_%A_%a.out

# Step 1 of 2 for the H-alpha datasets: true PNe -> pn_dataset_ha/, mimics -> mimic_dataset_ha/.
# Needs hash_true_pne.csv and mimic_catalog_ha.csv (see README section 10; the catalog is built by hand first).
# Each image is three requests (H-alpha, r, i). If a task is cut off, resubmit: finished images are skipped.
# Submit the negatives job AFTER this one finishes (it copies the zoom levels of these images):
#   jid=$(sbatch --parsable run_halpha_images.sl); sbatch --dependency=afterok:$jid run_halpha_negatives.sl

module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet

python build_pn_dataset_halpha.py \
    --catalog hash_true_pne.csv --out pn_dataset_ha \
    --source halpha --min-fov-arcsec 134 --min-diam-arcsec 6 --per-pn 2 --delay 0.3 \
    --class-id 0 --class-name pn \
    --shard "$SLURM_ARRAY_TASK_ID" --num-shards 8

python build_mimic_dataset_halpha.py \
    --catalog mimic_catalog_ha.csv --out mimic_dataset_ha \
    --source halpha --min-fov-arcsec 134 --min-diam-arcsec 6 --delay 0.3 \
    --shard "$SLURM_ARRAY_TASK_ID" --num-shards 8
