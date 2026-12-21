#!/bin/bash
#SBATCH --job-name=glp-3b-noise
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=00:30:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Is step 3B's stopping criterion reading the GLP or its own Monte-Carlo noise?
# See scripts/adhoc_3b_estimator_noise.py for why this has to be answered BEFORE the
# real 3B arms: a null result from a criterion that fires on sampling noise cannot be
# told apart from a null result about the prior.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/env_mn5.sh

TRAINED="${GLP_TRAINED_RUN:-$GLP_RUNS_ROOT/uniref50_500m_4096_d24}"
PILOT="${GLP_3B_PILOT:-$GLP_RUNS_ROOT/uniref50_500m_4096_d24_steering/steering_diffmean_hydro_3b_glp_adaptive_gravy_pilot}"

python scripts/adhoc_3b_estimator_noise.py \
  --trace "$PILOT/stop_trace.csv" \
  --ckpt "$TRAINED/checkpoints/glp_final.pt" \
  --scaler "$TRAINED/checkpoints/rep_statistics.pt" \
  "$@"
