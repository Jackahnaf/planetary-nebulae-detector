#!/bin/bash
#SBATCH --job-name=mimic_catalog
#SBATCH --partition=general
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2g
#SBATCH --time=01:00:00
#SBATCH --output=logs/mimic_catalog_%j.out

# Step 1 of 2: builds mimic_catalog.csv (queries SIMBAD; runs once).
# Needs hash_true_pne.csv, and hash_rejected_pne.csv if you exported it from HASH.

module purge
module add anaconda/2024.02

if [ -f hash_rejected_pne.csv ]; then
    python make_mimic_catalog.py --pn-catalog hash_true_pne.csv \
        --hash-rejected hash_rejected_pne.csv --out mimic_catalog.csv
else
    echo "No hash_rejected_pne.csv found - using SIMBAD objects only"
    python make_mimic_catalog.py --pn-catalog hash_true_pne.csv --out mimic_catalog.csv
fi
