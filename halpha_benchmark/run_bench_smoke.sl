#!/bin/bash
#SBATCH --job-name=bench_smoke
#SBATCH -p a100-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH -t 00:45:00
#SBATCH --output=logs/bench_smoke_%j.out

# 1) whole chain on a tiny synthetic dataset (checks the code + environment), 2) real data: 2 epochs on a subset for
# ResNet-50 and ConvNeXt-T + Grad-CAM on 40 images. Uses experiment=smoke so nothing mixes with real results.
BENCH_DIR=${BENCH_DIR:-$HOME/pn_project/halpha_benchmark}
module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet
mkdir -p logs
export TORCH_HOME=${TORCH_HOME:-$PWD/torch_cache}   # same folder prepare_weights_bench.py filled
set -e
python $BENCH_DIR/make_synthetic_bench.py --out synth_smoke --n-pn 30 --n-mimic 36
( cd synth_smoke && cp $BENCH_DIR/*.py . && python $BENCH_DIR/make_bench_splits.py --force && \
  python $BENCH_DIR/train_cls.py --smoke --fold 0 --set model.arch=resnet18 && echo "SYNTHETIC SMOKE OK" )
for a in resnet50 convnext_tiny; do
  python $BENCH_DIR/train_cls.py --config $BENCH_DIR/config_bench.yaml --smoke --split cv --fold 0 --variant main --set experiment=smoke model.arch=$a
  python $BENCH_DIR/gradcam_cls.py --config $BENCH_DIR/config_bench.yaml --run runs_bench/smoke/main__$a/cv/fold0 --examples 3
done
echo "REAL-DATA SMOKE OK: look at runs_bench/smoke/*/cv/fold0/cam_examples/ and the crops in the log"
