#!/bin/bash
#SBATCH --job-name=bench2
#SBATCH -p a100-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH -t 08:00:00
#SBATCH --array=0-29%8
#SBATCH --output=logs/bench2_%a_%A.out

# Cleaned dataset (bench_v2_clean), 30 GPU runs from bench_jobs_v2.txt:
#   0-11  H-alpha only (main): ResNet-18, ResNet-50, ConvNeXt-T x 4 grouped CV folds
#   12-17 H-alpha only, external survey test: each model x (VPHAS+ -> IPHAS, IPHAS -> VPHAS+)
#   18-29 full (H-alpha, r, i) composite (rgb): the same 3 models x 4 folds, to compare with H-alpha only
# Rerun one failed task alone:  sbatch --array=17 run_bench_v2_array.sl
BENCH_DIR=${BENCH_DIR:-$HOME/pn_project/halpha_benchmark}
module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet
mkdir -p logs
export TORCH_HOME=${TORCH_HOME:-$PWD/torch_cache}   # same folder prepare_weights_bench.py filled
ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $BENCH_DIR/bench_jobs_v2.txt)
echo "task $SLURM_ARRAY_TASK_ID: train_cls.py $ARGS"
python $BENCH_DIR/train_cls.py --config $BENCH_DIR/config_bench_v2.yaml $ARGS
