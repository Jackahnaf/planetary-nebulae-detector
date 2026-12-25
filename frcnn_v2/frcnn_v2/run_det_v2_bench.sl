#!/bin/bash
#SBATCH --job-name=det2_bench
#SBATCH -p general
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16g
#SBATCH -t 02:00:00
#SBATCH --output=logs/det2_bench_%j.out

# Turns the detector's predictions into one PN score per object (same held-out images as the CNNs), then
# rebuilds the v2 benchmark report with the detector in the leaderboard (section 1) and section 1b.
module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet
PROJ=${PROJ:-$HOME/pn_project}
DET_DIR=${DET_DIR:-$PROJ/frcnn_v2}
CFG=$DET_DIR/config_halpha_v2.yaml
export PYTHONPATH=$DET_DIR:$PYTHONPATH   # the benchmark code imports pndet_common.py from the detector folder
cd $PROJ
mkdir -p logs
export TORCH_HOME=${TORCH_HOME:-$PROJ/torch_cache}   # COCO weights put there by prepare_weights.py (login node)
BENCH_DIR=${BENCH_DIR:-$PROJ/halpha_benchmark}
set -e
python $BENCH_DIR/baselines_cls.py --config $BENCH_DIR/config_bench_v2.yaml --detector-only
python $BENCH_DIR/analyze_bench.py --config $BENCH_DIR/config_bench_v2.yaml --ref ${REF:-main__convnext_tiny}
echo "DET BENCH DONE"
