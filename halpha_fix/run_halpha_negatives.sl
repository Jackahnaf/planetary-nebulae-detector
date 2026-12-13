#!/bin/bash
#SBATCH --job-name=ha_negatives
#SBATCH --partition=general
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4g
#SBATCH -t 14:00:00
#SBATCH --array=0-7
#SBATCH --output=logs/ha_negatives_%A_%a.out

# Step 2 of 2: star-field negatives -> negative_dataset_ha/. Run after run_halpha_images.sl has finished.
# Only star fields exist here: the IPHAS / VPHAS+ footprints are the Galactic plane (no high-latitude sky).
#
# DEFECT-AWARE (halpha_fix): a defective frame is shifted off the defect (staying clear of known objects), and
# if that fails a new random position is drawn. Re-creates any negatives that qc_halpha_images.py --apply set aside.
# Per-image attempts: negative_dataset_ha/fetch_log_shard<N>.csv.

module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet
mkdir -p logs

python make_negatives_halpha.py \
    --out negative_dataset_ha --n-empty 0 --n-starfield 1600 --star-max-b 5 \
    --match pn_dataset_ha mimic_dataset_ha \
    --exclude hash_true_pne.csv hash_rejected_pne.csv mimic_catalog_ha.csv \
    --force-source halpha --tries 40 --delay 0.3 \
    --max-shifts 2 --max-frames-per-image 20 \
    --shard "$SLURM_ARRAY_TASK_ID" --num-shards 8
