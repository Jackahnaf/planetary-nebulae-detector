#!/bin/bash
#SBATCH --job-name=srch_rescore
#SBATCH -p a100-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64g
#SBATCH -t 08:00:00
#SBATCH --output=logs/srch_rescore_%j.out

# STEP 2 (end): merge the seven scans into sky candidates, score each with every model on the exact crop,
# apply thresholds and the consensus tiers. MANIFEST=negatives for the calibration set.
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
python pn_search/merge_rescore.py --config $CFG --manifest ${MANIFEST:-tiles}
