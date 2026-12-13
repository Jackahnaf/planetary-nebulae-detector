#!/bin/bash
#SBATCH --job-name=srch_fetch
#SBATCH -p general
#SBATCH -n 1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4g
#SBATCH -t 24:00:00
#SBATCH --array=0-7
#SBATCH --output=logs/srch_fetch_%A_%a.out

# STEP 1: fetch the tiles (CPU, network). 8 shards, about 4,400 tiles (13,000 hips2fits requests) each.
# Same fetch + defect code as the training set. If a shard is cut off, resubmit: saved tiles are skipped.
# Keep it at 8 shards: hips2fits is a shared public service.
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
python pn_search/fetch_tiles.py --config $CFG --shard "$SLURM_ARRAY_TASK_ID" --num-shards 8 ${RETRY:+--retry-failed}
