#!/bin/bash
#SBATCH --job-name=det2_setup
#SBATCH -p general
#SBATCH -n 1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8g
#SBATCH -t 00:30:00
#SBATCH --output=logs/det2_setup_%j.out

# CPU, a few minutes. Puts the detector runs on scratch (runs_det symlink), then builds splits_ha_v2_clean.json
# from splits_ha.json and checks it against the CNN benchmark's folds. Must end with "DET SPLITS V2 OK".
module purge
module add anaconda/2024.02
eval "$(conda shell.bash hook)"
conda activate pndet
PROJ=${PROJ:-$HOME/pn_project}
DET_DIR=${DET_DIR:-$PROJ/frcnn_v2}
CFG=$DET_DIR/config_halpha_v2.yaml
cd $PROJ
mkdir -p logs
export TORCH_HOME=${TORCH_HOME:-$PROJ/torch_cache}   # COCO weights put there by prepare_weights.py (login node)
set -e
if [ ! -e runs_det ]; then
    if [ -L runs_bench ]; then SCR=$(dirname "$(readlink -f runs_bench)"); else SCR=/work/users/${USER:0:1}/${USER:1:1}/$USER; fi
    mkdir -p "$SCR/runs_det"
    ln -s "$SCR/runs_det" runs_det
fi
echo "runs_det -> $(readlink -f runs_det)"
df -h "$(readlink -f runs_det)" | tail -1
echo "== settings that differ from the v1 detector config (should be paths / experiment only):"
diff config_halpha.yaml $CFG || true
python $DET_DIR/make_det_splits_v2.py --config $CFG --force --pn-mimic-only
