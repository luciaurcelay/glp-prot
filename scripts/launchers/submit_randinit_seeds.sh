#!/bin/bash
#SBATCH --job-name=glp-randinit-seeds
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Robustness for Experiment 1A (docs/steering_history.md §22): repeat the untrained-GLP
# control at additional init seeds.
#
# §22 used one seed (1234) and found glp_rand at 0.7853 against the trained 0.8967 and the
# SAE's 0.8416. A single random draw is itself a sample. The gap is far outside anything
# seed noise plausibly moves, but one 1A run costs ~10 minutes on an H100, so leaving the
# control at n=1 is indefensible rather than expensive.
#
# Each seed writes its own metrics (--metrics-suffix _randinit_s<seed>), so nothing
# overwrites §22's numbers or another seed's. The trained and SAE arms are NOT re-run here
# -- §22 already showed they reproduce the headline exactly, and re-running them three more
# times would just spend GPU on a known answer.
#
# Submit from the repo root (acc_debug takes one job at a time):
#   sbatch scripts/launchers/submit_randinit_seeds.sh [seed ...]

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

CONFIG="${GLP_RANDINIT_CONFIG:-configs/randinit_control_d24.yaml}"
TRAINED="${GLP_TRAINED_RUN:-$GLP_RUNS_ROOT/uniref50_500m_4096_d24}"
EVAL_DIR="${GLP_EVAL_DIR:-$GLP_DATA_ROOT/uniref50_500m_4096/swissprot/processed}"
SEEDS=("$@")
[ ${#SEEDS[@]} -eq 0 ] && SEEDS=(7 2026)

record_launch "randinit_control_d24" "seeds=${SEEDS[*]}"

for SEED in "${SEEDS[@]}"; do
  echo "=== glp_rand seed $SEED"
  python scripts/run_probing.py \
    --config "$CONFIG" \
    --methods glp_rand \
    --eval-dir "$EVAL_DIR" \
    --ckpt "$TRAINED/checkpoints/glp_final.pt" \
    --scaler "$TRAINED/checkpoints/rep_statistics.pt" \
    --n-shards-per-split 1 \
    --random-init-seed "$SEED" \
    --metrics-suffix "_randinit_s${SEED}" \
    --skip-leakage-check
done

echo "=== all seeds done; compare against §22 (seed 1234: 0.7853)"
