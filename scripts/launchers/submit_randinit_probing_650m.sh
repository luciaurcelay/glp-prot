#!/bin/bash
#SBATCH --job-name=glp-randinit-650m
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Experiment 1A at 650M (docs/steering_history.md §22 did it at 8M).
#
# Why repeat it: the 650M result (GLP 0.938 vs SAE 0.890 over 166 concepts, GLP winning
# 152/166) is quoted as an independent reproduction of the 8M probing claim, and it rests
# on the same best-of-pool protocol -- with a FAR larger pool. 24 x 5120 meta-neurons x 3
# u values = 368,640 candidates against the SAE's 10,240, a 36x asymmetry where 8M had 9x.
# If a search-budget artifact exists anywhere, it is here.
#
# 8M answer, for reference: untrained 0.7853 vs trained 0.8967, and BELOW the SAE's 0.8416.
#
# Resumable (metrics/probing_partial_randinit650.jsonl) -- 166 concepts x 3 methods on a
# 1B-parameter denoiser may exceed the 2h debug cap; just resubmit, it continues.
#
# Submit from the repo root:
#   sbatch scripts/launchers/submit_randinit_probing_650m.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

CONFIG="${GLP_RANDINIT650_CONFIG:-configs/randinit_control_650m_d24.yaml}"
TRAINED="${GLP_TRAINED_650M:-$GLP_RUNS_ROOT/esm650m_100m_4096_d24}"
EVAL_DIR="${GLP_EVAL_DIR_650M:-$GLP_DATA_ROOT/esm650m_pilot_l18/swissprot/processed}"

record_launch "randinit_control_650m_d24" "$CONFIG" "$@"

python scripts/run_probing.py \
  --config "$CONFIG" \
  --methods glp,glp_rand,sae \
  --eval-dir "$EVAL_DIR" \
  --ckpt "$TRAINED/checkpoints/glp_final.pt" \
  --scaler "$TRAINED/checkpoints/rep_statistics.pt" \
  --metrics-suffix _randinit650 \
  --skip-leakage-check \
  "$@"
