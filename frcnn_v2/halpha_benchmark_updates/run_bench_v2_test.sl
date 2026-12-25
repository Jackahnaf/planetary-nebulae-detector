#!/bin/bash
#SBATCH --job-name=bench2_test
#SBATCH -p a100-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH -t 08:00:00
#SBATCH --array=0-5
#SBATCH --output=logs/bench2_test_%a_%A.out

# LOCKED TEST SET, ONCE. Each task trains one model on ALL development data (inner split for early stopping) and
# scores the locked test images. 6 tasks (bench_jobs_v2_test.txt): ResNet-18/50 + ConvNeXt-T, H-alpha only (main)
# and composite (rgb). Every run is logged in runs_bench/bench_v2_clean/test_access.log.
# Rerun one failed task alone:  sbatch --array=3 halpha_benchmark/run_bench_v2_test.sl
BENCH_DIR=${BENCH_DIR:-$HOME/pn_project/halpha_benchmark}
module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet
mkdir -p logs
export TORCH_HOME=${TORCH_HOME:-$PWD/torch_cache}
export PYTHONPATH=${DET_DIR:-$HOME/pn_project/frcnn_v2}:$PYTHONPATH   # pndet_common.py
ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $BENCH_DIR/bench_jobs_v2_test.txt)
echo "task $SLURM_ARRAY_TASK_ID: train_cls.py $ARGS"
python $BENCH_DIR/train_cls.py --config $BENCH_DIR/config_bench_v2.yaml $ARGS
