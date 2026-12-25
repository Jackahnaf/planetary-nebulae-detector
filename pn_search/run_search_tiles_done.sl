#!/bin/bash
#SBATCH --job-name=srch_tiles
#SBATCH -p general
#SBATCH -n 1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8g
#SBATCH -t 01:00:00
#SBATCH --output=logs/srch_tiles_%j.out

# After the fetch array: merge the logs into tiles_manifest.csv and print the field coverage (coverage.txt).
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
python pn_search/fetch_tiles.py --config $CFG --merge
