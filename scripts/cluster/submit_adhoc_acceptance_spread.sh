#!/bin/bash
#SBATCH --job-name=glp-accspread
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=01:45:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# GPS-by-acceptance feasibility check (scripts/adhoc_acceptance_spread.py, notebook §80):
# push at all L, correct, decode all L -- is there any per-position score with enough
# between-position spread, and enough reliability, to accept the m best rewrites ON?
# Scoring pass only: one round, no multi-round generation, no folding, no arm. The stop
# condition is H1 (CV 3.8%, §73.2) plus H3's sign (§79): a positive rho(score, achieved
# gain) means acceptance would discard the steering's own wins.
#
# Both hosts in ONE job (each is minutes) so the CSVs land together under acc_debug's
# one-job-at-a-time limit.
#
#   sbatch scripts/cluster/submit_adhoc_acceptance_spread.sh [extra args...]

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/env_mn5.sh

# Host-dimensional contrast (320 vs 1280); the wrong file is caught by the script's dim
# guard rather than silently used.
C8M="${GLP_CONTRAST_8M:-/gpfs/projects/bsc70/bsc070332/glp-prot-runs/steering_crg/steering_diffmean_hydro_bidir_n40/gravy_contrast.json}"
C650M="${GLP_CONTRAST_650M:-/gpfs/projects/bsc70/bsc070332/glp-prot-runs/esm650m_100m_4096_d24_steer/steering_diffmean_hydro_650m_hydro_up_n40/gravy_contrast.json}"

# The 1B prior, always: config and checkpoint named together so the pair cannot
# half-resolve to the 500M one (notebook §64, memory `glp-config-checkpoint-pair`).
for HOST in ${GLP_HOSTS:-8m 650m}; do
  case "$HOST" in
    8m)   CONFIG=configs/esm8m_1b_stream_d24_steer.yaml;   TRAINED="$GLP_RUNS_ROOT/esm8m_1b_stream_d24";   CONTRAST="$C8M" ;;
    650m) CONFIG=configs/esm650m_1b_stream_d24_steer.yaml; TRAINED="$GLP_RUNS_ROOT/esm650m_1b_stream_d24"; CONTRAST="$C650M" ;;
  esac
  [ -f "$TRAINED/checkpoints/glp_final.pt" ] || { echo "no checkpoint at $TRAINED" >&2; exit 2; }
  # alpha is never pooled (§51): one out dir per alpha, so the two cannot overwrite.
  for A in ${GLP_ALPHAS:-5.0 1.0}; do
    echo; echo "################ accept/reject checks / $HOST / alpha=$A"
    python scripts/adhoc_acceptance_spread.py \
      --config "$CONFIG" \
      --ckpt "$TRAINED/checkpoints/glp_final.pt" \
      --scaler "$TRAINED/checkpoints/rep_statistics.pt" \
      --contrast "$CONTRAST" --host "$HOST" --alpha "$A" \
      --out "${GLP_OUT:-$GLP_RUNS_ROOT/acceptance_spread_checks}/a$A" "$@"
  done
done
