#!/bin/bash
#SBATCH --job-name=final_test_report
#SBATCH -p general
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16g
#SBATCH -t 02:00:00
#SBATCH --output=logs/final_test_report_%j.out

# After the CNN test runs and the detector test evaluation: GBM baselines on the test set, detector per-object test
# scores, then the report (section 1c = locked test set).
module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet
PROJ=${PROJ:-$HOME/pn_project}
DET_DIR=${DET_DIR:-$PROJ/frcnn_v2}
BENCH_DIR=${BENCH_DIR:-$PROJ/halpha_benchmark}
export PYTHONPATH=$DET_DIR:$PYTHONPATH
cd $PROJ
mkdir -p logs
export TORCH_HOME=${TORCH_HOME:-$PROJ/torch_cache}
set -e
python $BENCH_DIR/baselines_cls.py --config $BENCH_DIR/config_bench_v2.yaml --splits test
python $BENCH_DIR/analyze_bench.py --config $BENCH_DIR/config_bench_v2.yaml --ref ${REF:-main__convnext_tiny}
echo "FINAL TEST REPORT DONE"
