#!/bin/bash
#SBATCH --job-name=pn_train_cv
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH -p a100-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH -t 1-00:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/train_fold%a_%A.out

# One array task per cross-validation fold. If a task is cut off, resubmit with --resume added below.
module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet

python train.py --fold $SLURM_ARRAY_TASK_ID
# python train.py --fold $SLURM_ARRAY_TASK_ID --resume
