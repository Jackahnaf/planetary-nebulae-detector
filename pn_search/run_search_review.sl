#!/bin/bash
#SBATCH --job-name=srch_review
#SBATCH -p general
#SBATCH -n 1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16g
#SBATCH -t 03:00:00
#SBATCH --output=logs/srch_review_%j.out

# STEP 3: expected false positives (background calibration), cross-match against HASH / Li+2024 / Sun+2024 / SIMBAD
# (needs internet), ranked candidate list, report and contact sheets. Must end with "SEARCH REVIEW DONE".
module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet
PROJ=${PROJ:-$HOME/pn_project}
cd $PROJ
mkdir -p logs
export TORCH_HOME=${TORCH_HOME:-$PROJ/torch_cache}
# build_pn_dataset_halpha.py + halpha_defects.py (the v3 one used for the final QC) sit in $PROJ;
# bench_common/bench_torch in halpha_benchmark/; pndet_* in frcnn_v2/
export PYTHONPATH=$PROJ/pn_search:$PROJ:$PROJ/halpha_benchmark:$PROJ/frcnn_v2:$PYTHONPATH
CFG=${CFG:-pn_search/config_search.yaml}
set -e
python pn_search/calibrate_background.py report --config $CFG
python pn_search/crossmatch.py --config $CFG --datasets pn_dataset_ha mimic_dataset_ha --bench-splits splits_bench_v2.json
python pn_search/contact_sheets.py --config $CFG
echo "SEARCH REVIEW DONE"
