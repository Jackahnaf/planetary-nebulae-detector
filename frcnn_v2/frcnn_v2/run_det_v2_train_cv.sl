#!/bin/bash
#SBATCH --job-name=det2_train
#SBATCH -p a100-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH -t 1-00:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/det2_train_fold%a_%A.out

# Faster R-CNN on the cleaned frames, one array task per CV fold (same 4 folds as the CNN benchmark).
# Safe to resubmit: a finished fold is skipped, a fold that was cut off resumes from its last.pt.
# Rerun one fold alone:  sbatch --array=2 frcnn_v2/run_det_v2_train_cv.sl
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
F=$SLURM_ARRAY_TASK_ID
RUN=runs_det/frcnn_halpha_v2_clean/fold$F
if [ -f $RUN/done.json ]; then echo "fold $F already finished ($RUN/done.json)"; exit 0; fi
RESUME=""
if [ -f $RUN/last.pt ]; then RESUME="--resume"; echo "resuming fold $F"; fi
python -c "import torch; print('cuda available:', torch.cuda.is_available())"
python $DET_DIR/train.py --config $CFG --fold $F $RESUME
