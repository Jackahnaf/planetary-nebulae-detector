#!/bin/bash
#SBATCH --job-name=srch_setup
#SBATCH -p general
#SBATCH -n 1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8g
#SBATCH -t 00:30:00
#SBATCH --output=logs/srch_setup_%j.out

# CPU, minutes. Puts search_runs/ on scratch (tiles are ~2-3 GB; home is nearly full), plans the tiles,
# fixes the thresholds from the locked-test predictions, lists the negative frames for the background calibration.
# Must end with "SEARCH SETUP OK".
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
if [ ! -e search_runs ]; then
    if [ -L runs_bench ]; then SCR=$(dirname "$(readlink -f runs_bench)"); else SCR=/work/users/${USER:0:1}/${USER:1:1}/$USER; fi
    mkdir -p "$SCR/search_runs"
    ln -s "$SCR/search_runs" search_runs
fi
echo "search_runs -> $(readlink -f search_runs)"
python pn_search/plan_tiles.py --config $CFG
python pn_search/thresholds.py --config $CFG
python pn_search/calibrate_background.py manifest --config $CFG --negatives negative_dataset_ha \
    --splits splits_ha_v2_clean.json splits_bench_v2.json
echo "SEARCH SETUP OK"
