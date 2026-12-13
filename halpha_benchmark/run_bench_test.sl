#!/bin/bash
#SBATCH --job-name=bench_test
#SBATCH -p a100-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH -t 08:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/bench_test_%a_%A.out

# LOCKED TEST SET, run ONCE after every choice is frozen: trains on all dev data, scores the test set.
# Every run is logged in runs_bench/bench_v1/test_access.log.
BENCH_DIR=${BENCH_DIR:-$HOME/pn_project/halpha_benchmark}
module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet
mkdir -p logs
export TORCH_HOME=${TORCH_HOME:-$PWD/torch_cache}   # same folder prepare_weights_bench.py filled
ARCHS=(resnet50 convnext_tiny)
python $BENCH_DIR/train_cls.py --config $BENCH_DIR/config_bench.yaml --split test --variant main --set model.arch=${ARCHS[$SLURM_ARRAY_TASK_ID]}
