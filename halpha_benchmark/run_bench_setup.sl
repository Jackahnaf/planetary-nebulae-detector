#!/bin/bash
#SBATCH --job-name=bench_setup
#SBATCH -p general
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16g
#SBATCH -t 04:00:00
#SBATCH --output=logs/bench_setup_%j.out

# CPU: leakage audit + benchmark splits, then the non-CNN baselines and the detector's per-object scores.
BENCH_DIR=${BENCH_DIR:-$HOME/pn_project/halpha_benchmark}
module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet
mkdir -p logs
export TORCH_HOME=${TORCH_HOME:-$PWD/torch_cache}   # same folder prepare_weights_bench.py filled
python $BENCH_DIR/make_bench_splits.py --config $BENCH_DIR/config_bench.yaml
python $BENCH_DIR/baselines_cls.py --config $BENCH_DIR/config_bench.yaml
