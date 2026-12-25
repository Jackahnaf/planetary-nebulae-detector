#!/bin/bash
#SBATCH --job-name=mimic_images
#SBATCH --partition=general
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2g
#SBATCH --time=06:00:00
#SBATCH --array=0-7
#SBATCH --output=logs/mimic_%A_%a.out

# Step 2 of 2: downloads the mimic images into mimic_dataset/ (needs mimic_catalog.csv).
# Eight array tasks each build 1/8. If one times out, just resubmit; finished images are skipped.

module purge
module add anaconda/2024.02

python build_mimic_dataset.py \
    --shard "$SLURM_ARRAY_TASK_ID" \
    --num-shards 8
