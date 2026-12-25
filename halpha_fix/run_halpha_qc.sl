#!/bin/bash
#SBATCH --job-name=ha_qc
#SBATCH --partition=general
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4g
#SBATCH -t 02:00:00
#SBATCH --output=logs/ha_qc_%j.out

# Defect report for all three H-alpha folders (about 0.05 s per frame, so a few minutes; fine on a login node too).
# DRY RUN by default: writes qc_report_<folder>.csv and prints the rejection rate by category. Changes nothing.
# To set the defective frames aside so the builders re-create them:   sbatch --export=ALL,APPLY=1 run_halpha_qc.sl
# Full repair chain in one go:
#   q=$(sbatch --parsable --export=ALL,APPLY=1 run_halpha_qc.sl)
#   i=$(sbatch --parsable --dependency=afterok:$q run_halpha_images.sl)
#   n=$(sbatch --parsable --dependency=afterok:$i run_halpha_negatives.sl)
#   sbatch --dependency=afterok:$n run_halpha_qc.sl          # final check: should report ~0 defective

module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet
mkdir -p logs

python qc_halpha_images.py --folders pn_dataset_ha mimic_dataset_ha negative_dataset_ha ${APPLY:+--apply}
