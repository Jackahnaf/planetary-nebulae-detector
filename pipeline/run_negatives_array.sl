#!/bin/bash
#SBATCH --job-name=negatives
#SBATCH --partition=general
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2g
#SBATCH --time=06:00:00
#SBATCH --array=0-7
#SBATCH --output=logs/negatives_%A_%a.out

# Empty-sky and star-field negatives -> negative_dataset/
# Independent of the PN and mimic runs; it only READS pn_dataset/ and mimic_dataset/
# (to copy their zoom and survey mix) and the catalog CSVs (to avoid known objects).
# If a task times out or fails, resubmit; finished images are skipped.

module purge
module add anaconda/2024.02

python make_negatives.py \
    --out negative_dataset \
    --n-empty 800 \
    --n-starfield 800 \
    --shard "$SLURM_ARRAY_TASK_ID" \
    --num-shards 8
