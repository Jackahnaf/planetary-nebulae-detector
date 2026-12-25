#!/bin/bash
#SBATCH --job-name=pn_eval_test
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH -p a100-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH -t 02:00:00
#SBATCH --output=logs/eval_test_%j.out

# FINAL EVALUATION ON THE LOCKED TEST SET. Submit this once, at the very end, after
# model selection and the threshold (runs/<experiment>/threshold.json) are settled.
module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet

python evaluate.py --split test --final
