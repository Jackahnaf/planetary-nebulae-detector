#!/bin/bash
#SBATCH --job-name=raw_cov
#SBATCH --partition=general
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8g
#SBATCH -t 02:00:00
#SBATCH --output=logs/raw_cov_%j.out

# Coverage check for the RAW-FRAME option (no rebuild, no model change). Reads only the raw frames already in
# RAW_DIR, so run it on a SAMPLE of downloaded fields first.
#
#   sbatch --export=ALL,RAW_DIR=raw_frames run_raw_coverage.sl
#
# Output: coverage_report_objects.csv and coverage_report_summary.txt in the project folder.

RAW_DIR=${RAW_DIR:-raw_frames}

module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet
mkdir -p logs

python raw_frames.py selftest --tmp raw_selftest_tmp            # 1. code check, no data needed (must print PASSED)
python raw_frames.py index --folder "$RAW_DIR" --out raw_index.csv   # 2. index the downloaded frames (band counts printed)
python raw_coverage_check.py --index raw_index.csv \
    --pn hash_true_pne.csv --mimic mimic_catalog_ha.csv \
    --placements 3 --qc --out coverage_report                   # 3. coverage + clean-tile rate
