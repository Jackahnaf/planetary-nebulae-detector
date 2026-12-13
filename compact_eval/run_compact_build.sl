#!/bin/bash
#SBATCH --job-name=compact_img
#SBATCH --partition=general
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4g
#SBATCH -t 12:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/compact_img_%A_%a.out

# Step 2: image cutouts for the COMPACT test set (needs network, like run_halpha_images.sl). Submit from ~/pn_project.
# Needs pn_compact_catalog.csv and mimic_catalog_compact_clean.csv (step 1, run on the login node).
# Uses the SAME defect-aware builders as the main dataset (halpha_defects.py must sit next to them).
# Compact objects need a tighter field of view than the main set: the builder's --max-upsample 2 limit still stops
# it zooming past twice the survey's native pixel scale, and --min-box-px 12 keeps boxes that are small but visible.
# If a task is cut off, resubmit: finished images are skipped.
module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet
mkdir -p logs

python build_pn_dataset_halpha.py \
    --catalog pn_compact_catalog.csv --out pn_compact_ha \
    --source halpha --min-fov-arcsec 60 --min-diam-arcsec 2 --min-box-px 12 --per-pn 2 --delay 0.3 \
    --class-id 0 --class-name pn \
    --max-shifts 3 --max-redraws 3 --max-frames-per-target 12 \
    --shard "$SLURM_ARRAY_TASK_ID" --num-shards 4

python build_mimic_dataset_halpha.py \
    --catalog mimic_catalog_compact_clean.csv --out mimic_compact_ha \
    --source halpha --min-fov-arcsec 60 --min-diam-arcsec 2 --min-box-px 12 --delay 0.3 \
    --max-shifts 3 --max-redraws 3 --max-frames-per-target 12 \
    --shard "$SLURM_ARRAY_TASK_ID" --num-shards 4
