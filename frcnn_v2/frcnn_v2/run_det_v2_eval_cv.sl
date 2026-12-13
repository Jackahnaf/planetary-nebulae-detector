#!/bin/bash
#SBATCH --job-name=det2_eval
#SBATCH -p a100-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH -t 02:00:00
#SBATCH --output=logs/det2_eval_cv_%j.out

# Pools the 4 validation folds: detector report (FP/deg2, PR curves, ...) + per-image predictions with image names
# (runs_det/frcnn_halpha_v2_clean/cv_eval/), and saves the operating threshold (threshold.json).
module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet
PROJ=${PROJ:-$HOME/pn_project}
DET_DIR=${DET_DIR:-$PROJ/frcnn_v2}
CFG=$DET_DIR/config_halpha_v2.yaml
cd $PROJ
mkdir -p logs
export TORCH_HOME=${TORCH_HOME:-$PROJ/torch_cache}   # COCO weights put there by prepare_weights.py (login node)
python $DET_DIR/evaluate.py --config $CFG --split cv
