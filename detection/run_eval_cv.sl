#!/bin/bash
#SBATCH --job-name=pn_eval_cv
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH -p a100-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH -t 02:00:00
#SBATCH --output=logs/eval_cv_%j.out

# Pools the four validation folds, reports everything, and saves the operating threshold.
module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet

python evaluate.py --split cv
