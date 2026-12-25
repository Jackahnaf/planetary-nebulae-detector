#!/bin/bash
#SBATCH --job-name=p23_train
#SBATCH -p a100-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH -t 08:00:00
#SBATCH --output=logs/p23_train_%a_%A.out

# One training run per array task. The job list and array range come from the sbatch command line:
#   sbatch --array=0-29%8 --export=ALL,JOBS=robustness_p23/bench_jobs_p3_eq.txt     robustness_p23/run_p23_array.sl
#   sbatch --array=0-23%8 --export=ALL,JOBS=robustness_p23/bench_jobs_p2_snrm_cv.txt robustness_p23/run_p23_array.sl
# Submit from ~/pn_project with logs/ existing. Rerun one failed task:  sbatch --array=5 --export=ALL,JOBS=... run_p23_array.sl
BENCH_DIR=${BENCH_DIR:-halpha_benchmark}
module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet
mkdir -p logs
export PYTHONPATH=$PWD:$PWD/frcnn_v2:${PYTHONPATH:-}
export TORCH_HOME=${TORCH_HOME:-$PWD/torch_cache}
ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$JOBS")
echo "task $SLURM_ARRAY_TASK_ID of $JOBS: train_cls.py $ARGS"
python $BENCH_DIR/train_cls.py --config $BENCH_DIR/config_bench_v2.yaml $ARGS
