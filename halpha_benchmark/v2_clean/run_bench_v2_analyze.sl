#!/bin/bash
#SBATCH --job-name=bench2_report
#SBATCH -p general
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16g
#SBATCH -t 02:00:00
#SBATCH --output=logs/bench2_report_%j.out

# Pools the v2 runs into runs_bench/bench_v2_clean/report/report.md (+ tables/, figures/).
BENCH_DIR=${BENCH_DIR:-$HOME/pn_project/halpha_benchmark}
module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet
mkdir -p logs
export TORCH_HOME=${TORCH_HOME:-$PWD/torch_cache}   # same folder prepare_weights_bench.py filled
python $BENCH_DIR/analyze_bench.py --config $BENCH_DIR/config_bench_v2.yaml --ref ${REF:-main__convnext_tiny}
