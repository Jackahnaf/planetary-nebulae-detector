#!/bin/bash
#SBATCH --job-name=pn_train_full
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH -p a100-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH -t 1-00:00:00
#SBATCH --output=logs/train_full_%j.out

# Final model on all non-test data, for the number of epochs the CV folds found best.
# Submit only after the four CV folds have finished.
module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet

python train.py --fold full
