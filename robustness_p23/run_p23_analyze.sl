#!/bin/bash
#SBATCH --job-name=p23_analyze
#SBATCH --partition=general
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8g
#SBATCH -t 00:30:00
#SBATCH --output=logs/p23_analyze_%j.out

# After the training arrays: equal-size cross-survey table, and S/N-matched-training results scored the same way as the
# originals (matched and in-quartile AUCs). Submit from ~/pn_project.
module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet
export PYTHONPATH=$PWD:$PWD/robustness_p23:${PYTHONPATH:-}

python robustness_p23/analyze_equal_survey.py --runs-dir runs_bench --experiment bench_v2_eq --out robustness_p23/eq_survey
python robustness_p23/collect_existing.py --runs-dir runs_bench --experiment bench_v2_snrm --splits cv \
    --variants main_snrm rgb_snrm --archs resnet18 resnet50 convnext_tiny --out robustness_p23/predictions_snrm.csv
python robustness_p23/match_and_score.py --pred robustness_p23/predictions_snrm.csv --out robustness_p23/rescore_snrm
python robustness_p23/brightness_report.py --pred robustness_p23/predictions_snrm.csv --out robustness_p23/brightness_snrm
