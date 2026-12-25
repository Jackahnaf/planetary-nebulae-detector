#!/bin/bash
#SBATCH --job-name=ha_selftest
#SBATCH --partition=general
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2g
#SBATCH -t 00:20:00
#SBATCH --output=logs/ha_selftest_%j.out

# One-off live check of the new fetch code (needs the same internet access as the image jobs).
# Prints whether --fetch-format fits is safe and downloads the optional coverage maps into mocs/.
# Look at selftest_out/*.png afterwards.

module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet
mkdir -p logs

python ha_fetch_selftest.py --coverage halpha_coverage.csv --n 6
python ha_fetch_selftest.py --download-mocs mocs
