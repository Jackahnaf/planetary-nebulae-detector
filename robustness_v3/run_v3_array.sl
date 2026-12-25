#!/bin/bash
#SBATCH --job-name=bench3
#SBATCH -p a100-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH -t 08:00:00
#SBATCH --output=logs/bench3_%a_%A.out

# One CV training run per array task (same recipe as run_bench_v2_array.sl: same config, only the channel / seed differ).
# Give the job list and the array range on the command line, e.g.
#   sbatch --array=0-23%8  --export=ALL,JOBS=robustness_v3/jobs_A_ablation.txt  robustness_v3/run_v3_array.sl
# Rerun one failed task alone: sbatch --array=17 --export=ALL,JOBS=... robustness_v3/run_v3_array.sl
# A rerun overwrites that run's folder (fixed names), so nothing needs deleting first.
# Needs the two patched files copied over halpha_benchmark/ (bench_common.py, train_cls.py; see README_v3.md).
BENCH_DIR=${BENCH_DIR:-$HOME/pn_project/halpha_benchmark}
module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet
mkdir -p logs
export TORCH_HOME=${TORCH_HOME:-$PWD/torch_cache}
export PYTHONPATH=${DET_DIR:-$HOME/pn_project/frcnn_v2}:$PYTHONPATH   # pndet_common.py
: "${JOBS:?pass --export=ALL,JOBS=<job list>}"
ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $JOBS)
echo "task $SLURM_ARRAY_TASK_ID: train_cls.py $ARGS"
python $BENCH_DIR/train_cls.py --config $BENCH_DIR/config_bench_v2.yaml $ARGS
