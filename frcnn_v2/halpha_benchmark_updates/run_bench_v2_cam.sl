#!/bin/bash
#SBATCH --job-name=bench2_cam
#SBATCH -p a100-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16g
#SBATCH -t 04:00:00
#SBATCH --array=0-11%6
#SBATCH --output=logs/bench2_cam_%a_%A.out

# Grad-CAM region analysis (v2, cleaned data) on every held-out CV image of the three H-alpha-only models:
# tasks 0-3 ResNet-18, 4-7 ResNet-50, 8-11 ConvNeXt-T (4 folds each). Uses the CV models already trained
# (runs_bench/bench_v2_clean/main__*/cv/fold*/best.pt); it trains nothing and does not touch the locked test set.
# Rerun one failed task alone:  sbatch --array=5 halpha_benchmark/run_bench_v2_cam.sl
BENCH_DIR=${BENCH_DIR:-$HOME/pn_project/halpha_benchmark}
module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet
mkdir -p logs
export TORCH_HOME=${TORCH_HOME:-$PWD/torch_cache}
export PYTHONPATH=${DET_DIR:-$HOME/pn_project/frcnn_v2}:$PYTHONPATH   # pndet_common.py
MODELS=(main__resnet18 main__resnet50 main__convnext_tiny)
M=${MODELS[$((SLURM_ARRAY_TASK_ID / 4))]}
RUN=runs_bench/bench_v2_clean/$M/cv/fold$((SLURM_ARRAY_TASK_ID % 4))
if [ ! -f $RUN/best.pt ]; then echo "missing $RUN/best.pt"; exit 1; fi
python $BENCH_DIR/gradcam_cls.py --config $BENCH_DIR/config_bench_v2.yaml --run $RUN
