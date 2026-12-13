#!/bin/bash
#SBATCH --job-name=pn_smoke
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH -p a100-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH -t 00:30:00
#SBATCH --output=logs/smoke_%j.out

# 2-epoch dry run on ~20 images, then a validation-fold evaluation. Checks the whole pipeline
# (data loading, model, training, checkpoints, metrics, reports) before the real run.
# Uses its own experiment name so it cannot mix with real results.
module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet

python train.py --fold 0 --smoke --set experiment=smoke_test
python evaluate.py --split val --fold 0 --set experiment=smoke_test eval.bootstrap=20 --no-viz
