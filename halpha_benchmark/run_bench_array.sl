#!/bin/bash
#SBATCH --job-name=bench
#SBATCH -p a100-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH -t 08:00:00
#SBATCH --array=0-63%8
#SBATCH --output=logs/bench_%a_%A.out

# One line of bench_jobs.txt per array task (64 runs: models x folds x variants; see README_benchmark.md).
# A failed task can be rerun alone:  sbatch --array=17 run_bench_array.sl
BENCH_DIR=${BENCH_DIR:-$HOME/pn_project/halpha_benchmark}
module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet
mkdir -p logs
export TORCH_HOME=${TORCH_HOME:-$PWD/torch_cache}   # same folder prepare_weights_bench.py filled
ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $BENCH_DIR/bench_jobs.txt)
echo "task $SLURM_ARRAY_TASK_ID: train_cls.py $ARGS"
python $BENCH_DIR/train_cls.py --config $BENCH_DIR/config_bench.yaml $ARGS
