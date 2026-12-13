#!/bin/bash
#SBATCH --job-name=compact_pred
#SBATCH -p a100-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24g
#SBATCH -t 02:00:00
#SBATCH --output=logs/compact_pred_%j.out

# Step 4 (GPU, short): score the compact images with the already-trained benchmark models (no retraining), then score.
# Submit from ~/pn_project after step 3. Results: compact_eval/results.txt, results.csv, results.pdf
module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet
mkdir -p logs
export TORCH_HOME=${TORCH_HOME:-$PWD/torch_cache}
export PYTHONPATH=$PWD:$PWD/halpha_benchmark:$PWD/frcnn_v2:$PYTHONPATH

python compact_eval/predict_compact.py --config compact_eval/config_compact.yaml \
    --train-config halpha_benchmark/config_bench_v2.yaml --runs-dir runs_bench --experiment bench_v2_clean \
    --variants main rgb --archs resnet18 resnet50 convnext_tiny \
    --out compact_eval/predictions_compact.csv

python compact_eval/match_and_score.py --pred compact_eval/predictions_compact.csv --out compact_eval/results
