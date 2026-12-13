#!/bin/bash
#SBATCH --job-name=det2_full
#SBATCH -p a100-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH -t 1-00:00:00
#SBATCH --output=logs/det2_full_%j.out

# LATER, not now: final detector on all non-test data (epochs = median best epoch of the 4 folds).
# Only needed for the locked-test comparison, together with the CNNs' final test run.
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
python $DET_DIR/train.py --config $CFG --fold full
