#!/bin/bash
#SBATCH --job-name=bench_cam
#SBATCH -p a100-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16g
#SBATCH -t 04:00:00
#SBATCH --array=0-7
#SBATCH --output=logs/bench_cam_%a_%A.out

# Grad-CAM region analysis on every held-out CV image, for ResNet-50 (tasks 0-3) and ConvNeXt-T (tasks 4-7).
BENCH_DIR=${BENCH_DIR:-$HOME/pn_project/halpha_benchmark}
module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet
mkdir -p logs
export TORCH_HOME=${TORCH_HOME:-$PWD/torch_cache}   # same folder prepare_weights_bench.py filled
MODELS=(main__resnet50 main__convnext_tiny)
M=${MODELS[$((SLURM_ARRAY_TASK_ID / 4))]}
python $BENCH_DIR/gradcam_cls.py --config $BENCH_DIR/config_bench.yaml --run runs_bench/bench_v1/$M/cv/fold$((SLURM_ARRAY_TASK_ID % 4))
