#!/bin/bash
#SBATCH --job-name=bench2_setup
#SBATCH -p general
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16g
#SBATCH -t 04:00:00
#SBATCH --output=logs/bench2_setup_%j.out

# CPU, cleaned dataset (bench_v2_clean): pre-flight check, re-measure H-alpha snr, rebuild the benchmark splits
# + leakage audit (splits_bench_v2.json, audit_*.csv), then the non-CNN baselines. Submit from pn_project/.
BENCH_DIR=${BENCH_DIR:-$HOME/pn_project/halpha_benchmark}
CFG=$BENCH_DIR/config_bench_v2.yaml
module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet
mkdir -p logs
export TORCH_HOME=${TORCH_HOME:-$PWD/torch_cache}   # same folder prepare_weights_bench.py filled
set -e
# v1 caches were computed on the old (partly defective) pixels: keep them, but out of the way
STAMP=$(date +%Y%m%d_%H%M%S)
if [ -f features.csv ]; then mv features.csv features_v1_defective_$STAMP.csv; fi
mkdir -p audit_v1_$STAMP
for f in audit_*.csv; do if [ -f "$f" ]; then mv "$f" audit_v1_$STAMP/; fi; done
python $BENCH_DIR/check_clean_inputs.py --config $CFG
python $BENCH_DIR/detectability_halpha.py --config $CFG --channel r
python $BENCH_DIR/make_bench_splits.py --config $CFG --force
python $BENCH_DIR/baselines_cls.py --config $CFG
echo "SETUP V2 DONE"
