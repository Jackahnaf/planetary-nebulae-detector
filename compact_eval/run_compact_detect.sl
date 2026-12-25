#!/bin/bash
#SBATCH --job-name=compact_qc
#SBATCH --partition=general
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8g
#SBATCH -t 01:00:00
#SBATCH --output=logs/compact_qc_%j.out

# Step 3 (CPU): defect screen (dry run, changes nothing) and H-alpha S/N of every compact frame.
# Submit from ~/pn_project after step 2 has finished. The S/N uses the same code and definition as the main paper.
module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet
mkdir -p logs
export PYTHONPATH=$PWD:$PWD/halpha_benchmark:$PWD/frcnn_v2:$PYTHONPATH

python qc_halpha_images.py --folders pn_compact_ha mimic_compact_ha
DET=$(ls detectability_halpha.py halpha_benchmark/v2_clean/detectability_halpha.py 2>/dev/null | head -1)
echo "using $DET"
python "$DET" --config compact_eval/config_compact.yaml
echo "files written: qc_report_pn_compact_ha.csv qc_report_mimic_compact_ha.csv detectability_compact.csv"
