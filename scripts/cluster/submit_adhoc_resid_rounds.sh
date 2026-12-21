#!/bin/bash
#SBATCH --job-name=glp-residrnd
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# §74 checks 3 and 4 (scripts/adhoc_resid_rounds.py): does resid(L | pppl) move along the
# decoding loop, and which signal predicts the round that should have been chosen? No
# generation and no folding -- the per-round sequences and their pLDDT already exist (the
# 2026-12-10 trajectory runs), and d/delta_d are joined from §73.5's CSV. The new cost is
# a sequence-level GLP loss and an exact pseudo-perplexity per row.
#
#   sbatch scripts/cluster/submit_adhoc_resid_rounds.sh [extra args...]

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/env_mn5.sh

S="$GLP_RUNS_ROOT/esm8m_1b_stream_d24_steer"
TRAINED="$GLP_RUNS_ROOT/esm8m_1b_stream_d24"      # the 1B prior, always
CONTRAST="${GLP_CONTRAST:-/gpfs/projects/bsc70/bsc070332/glp-prot-runs/steering_crg/steering_diffmean_hydro_bidir_n40/gravy_contrast.json}"

RUNS=()
for m in m01 m025 m05 m10; do
  R="$S/steering_diffmean_hydro_mwin_random_gravy_r10_${m}_n20_norep_8m1b_prior1b_traj"
  [ -f "$R/fold_rounds.csv" ] && RUNS+=("$R")
done
[ "${#RUNS[@]}" -gt 0 ] || { echo "no trajectory runs with fold_rounds.csv under $S" >&2; exit 2; }

python scripts/adhoc_resid_rounds.py \
  --config configs/esm8m_1b_stream_d24_steer.yaml \
  --ckpt "$TRAINED/checkpoints/glp_final.pt" \
  --scaler "$TRAINED/checkpoints/rep_statistics.pt" \
  --runs "${RUNS[@]}" \
  --displacement-csv "$GLP_RUNS_ROOT/feasible_set_checks_delta/displacement_vs_fold.csv" \
  --out "${GLP_OUT:-$GLP_RUNS_ROOT/resid_checks}" \
  "$@"
