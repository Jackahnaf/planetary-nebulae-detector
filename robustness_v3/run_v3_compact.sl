#!/bin/bash
#SBATCH --job-name=v3_compact
#SBATCH -p a100-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24g
#SBATCH -t 04:00:00
#SBATCH --output=logs/v3_compact_%j.out

# OPTIONAL, after jobs_A / jobs_B1 have finished: score the compact PN / mimic set (2-6 arcsec; images already built by
# compact_eval) with the new models. Same eligibility rule (fold models that never saw the object's sky block).
# Submit from ~/pn_project:  sbatch robustness_v3/run_v3_compact.sl
module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet
mkdir -p logs
export TORCH_HOME=${TORCH_HOME:-$PWD/torch_cache}
export PYTHONPATH=$PWD:$PWD/halpha_benchmark:$PWD/frcnn_v2:$PYTHONPATH

# ablation models (original seed) + seeds 1-2 of Ha-only and composite
python compact_eval/predict_compact.py --config compact_eval/config_compact.yaml \
    --train-config halpha_benchmark/config_bench_v2.yaml --runs-dir runs_bench --experiment bench_v3_seeds \
    --variants ha_r ha_i main_s1 main_s2 rgb_s1 rgb_s2 --archs resnet18 resnet50 convnext_tiny \
    --out compact_eval/predictions_compact_v3.csv
python compact_eval/match_and_score.py --pred compact_eval/predictions_compact_v3.csv --out compact_eval/results_v3
