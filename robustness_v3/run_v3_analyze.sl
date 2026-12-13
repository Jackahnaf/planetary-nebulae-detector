#!/bin/bash
#SBATCH --job-name=v3_report
#SBATCH -p general
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16g
#SBATCH -t 01:00:00
#SBATCH --output=logs/v3_report_%j.out

# CPU only. Reads existing CV predictions (no test set). Seed/ablation report + precision-recall/calibration report.
# SEEDS="0 1" for the PR/calibration metrics (default: 0 only, the original models).
module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet
mkdir -p logs
cd ${V3_DIR:-$PWD/robustness_v3}
R=../runs_bench
OUT=$R/bench_v3_seeds/report
mkdir -p $OUT
python analyze_seeds_ablation.py --roots $R/bench_v2_clean $R/bench_v3_seeds --out $OUT/seeds
python analyze_pr_calibration.py --roots $R/bench_v2_clean $R/bench_v3_seeds --seeds ${SEEDS:-0} --out $OUT/prcal \
    $( [ -f ../compact_eval/predictions_compact.csv ] && echo --compact-csv ../compact_eval/predictions_compact.csv )
echo "wrote $OUT/seeds_*.txt, seeds_ablation.png, prcal.txt, prcal_*.csv, prcal.png"
