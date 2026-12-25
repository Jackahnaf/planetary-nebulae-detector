#!/bin/bash
#SBATCH --job-name=srch_scan
#SBATCH -p a100-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48g
#SBATCH -t 12:00:00
#SBATCH --array=0-6
#SBATCH --output=logs/srch_scan_%A_%a.out

# STEP 2: each model scans every clean tile on its own (task 0..6 = models in config order:
# detector, main__resnet18, main__resnet50, main__convnext_tiny, rgb__resnet18, rgb__resnet50, rgb__convnext_tiny).
# MANIFEST=negatives runs the same scan on the background-calibration frames (sbatch --export=ALL,MANIFEST=negatives ...).
# Cut off? Resubmit the same task: finished chunks are kept.
# CHECK_DENSE=40 only compares the dense map with exact crops on 40 tiles and exits (quick sanity check).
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
python pn_search/scan_models.py --config $CFG --task "$SLURM_ARRAY_TASK_ID" --manifest ${MANIFEST:-tiles} ${CHECK_DENSE:+--check-dense $CHECK_DENSE}
