#!/bin/bash
#SBATCH --job-name=pn_images
#SBATCH --partition=general
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2g
#SBATCH --time=06:00:00
#SBATCH --array=0-7
#SBATCH --output=logs/pn_%A_%a.out

# True planetary nebulae only (class 0) -> pn_dataset/
# Mimics are built separately by run_mimic_array.sl -> mimic_dataset/
# If a task times out or fails, resubmit; finished images are skipped.

module purge
module add anaconda/2024.02

python build_pn_dataset.py \
    --catalog hash_true_pne.csv \
    --out pn_dataset \
    --size 512 \
    --per-pn 2 \
    --source legacy,dss \
    --class-id 0 --class-name pn \
    --shard "$SLURM_ARRAY_TASK_ID" \
    --num-shards 8
