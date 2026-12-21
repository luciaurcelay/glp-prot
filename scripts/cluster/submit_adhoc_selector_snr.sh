#!/bin/bash
#SBATCH --job-name=glp-selsnr
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=00:30:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Task 0 (see scripts/adhoc_selector_snr.py): how much of the `off_manifold` site ranking
# is the prior and how much is the (t, eps) draw? Runs at the 1B prior on both hosts --
# 8M by default, pass `650m` as the first arg for the other one.
#
#   sbatch scripts/cluster/submit_adhoc_selector_snr.sh [8m|650m] [extra args...]

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/env_mn5.sh

HOST="${1:-8m}"; shift || true
case "$HOST" in
  8m)   CONFIG=configs/esm8m_1b_stream_d24_steer.yaml;   TRAINED="$GLP_RUNS_ROOT/esm8m_1b_stream_d24" ;;
  650m) CONFIG=configs/esm650m_1b_stream_d24_steer.yaml; TRAINED="$GLP_RUNS_ROOT/esm650m_1b_stream_d24" ;;
  *) echo "host must be 8m or 650m, got '$HOST'" >&2; exit 2 ;;
esac
# The 1B prior, always (CLAUDE.md / the 2026-12-09 ruling): config and checkpoint are
# named together here so the pair can't half-resolve to the 500M one (notebook §64).
[ -f "$TRAINED/checkpoints/glp_final.pt" ] || { echo "no checkpoint at $TRAINED" >&2; exit 2; }

CONTRAST="${GLP_CONTRAST:-/gpfs/projects/bsc70/bsc070332/glp-prot-runs/steering_crg/steering_diffmean_hydro_bidir_n40/gravy_contrast.json}"

python scripts/adhoc_selector_snr.py \
  --config "$CONFIG" \
  --ckpt "$TRAINED/checkpoints/glp_final.pt" \
  --scaler "$TRAINED/checkpoints/rep_statistics.pt" \
  --contrast "$CONTRAST" \
  --out "$GLP_RUNS_ROOT/selector_snr/$HOST" \
  "$@"
