#!/bin/bash
#SBATCH --job-name=p23_setup
#SBATCH --partition=general
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16g
#SBATCH -t 01:00:00
#SBATCH --output=logs/p23_setup_%j.out

# Problems 2 and 3, CPU part. Submit from ~/pn_project (mkdir -p logs first).
#  1. new splits (S/N-matched training sets, equal-size cross-survey draws) -> splits_bench_v2_p23.json
#  2. problem 2 on the predictions that ALREADY exist: gather, S/N-matched scoring, in-quartile AUCs
module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet
mkdir -p logs
export PYTHONPATH=$PWD:$PWD/halpha_benchmark:$PWD/robustness_p23:$PWD/frcnn_v2:${PYTHONPATH:-}
BENCH_DIR=${BENCH_DIR:-halpha_benchmark}

python robustness_p23/make_p23_splits.py --config $BENCH_DIR/config_bench_v2.yaml

python robustness_p23/collect_existing.py --runs-dir runs_bench --experiment bench_v2_clean \
    --variants main rgb --archs resnet18 resnet50 convnext_tiny --out robustness_p23/predictions_existing.csv
python robustness_p23/match_and_score.py --pred robustness_p23/predictions_existing.csv --out robustness_p23/rescore_existing
python robustness_p23/brightness_report.py --pred robustness_p23/predictions_existing.csv --out robustness_p23/brightness
echo "done: robustness_p23/rescore_existing.txt  robustness_p23/brightness.txt  splits_bench_v2_p23.json"
