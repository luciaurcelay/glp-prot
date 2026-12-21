#!/bin/bash
#SBATCH --job-name=glp-geo-sweep
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# The control §32 is missing: the CHORD at matched |move|.
#
# The geodesic arm recovers 7-20% of the chord's energy cost, but it also travels 2-4%
# LESS far, and per sequence the energy recovered correlates r=0.86-0.99 with exactly that
# shortfall. So the whole typicality gain may be "it moved less", not "it bent toward
# density". A linear/quadratic extrapolation says the geodesic still beats a shorter chord
# by 1.4-3.7x, but that is an extrapolation off ONE measured point per property.
#
# This sweep measures the chord's E(|move|) curve directly at four alphas bracketing the
# curved arm's achieved |move| (ratios 1.00 / 0.96 / 0.92 / 0.88 of canonical), so the
# comparison is an interpolation between measured points instead of an assumed exponent.
#
# --n-steps 1 makes the curved arm trivial on purpose: only the CHORD row (index 1) of each
# .npz is read here. Do not interpret the curved rows of these files as a geodesic run.
#
#   sbatch scripts/cluster/submit_geodesic_alpha_sweep.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/env_mn5.sh

CONFIG="${GLP_STEER_CONFIG:-configs/configs_lucia/esm8m_500m_4096_d24.yaml}"
TRAINED="${GLP_TRAINED_RUN:-$GLP_RUNS_ROOT/uniref50_500m_4096_d24}"
R="$GLP_RUNS_ROOT/steering_crg"
NSEQ="${GLP_NSEQ:-40}"

declare -A CONTRAST=(
  [gravy]="$R/steering_diffmean_hydro_bidir_n40/gravy_contrast.json"
  [charge]="$R/steering_diffmean_charge/charge_contrast.json"
  [instability]="$R/steering_diffmean_instability/instability_contrast.json"
)

for prop in ${GLP_PROPS:-gravy charge instability}; do
  c="${CONTRAST[$prop]}"
  if [ ! -f "$c" ]; then echo "!!! no contrast for $prop at $c -- skipping" >&2; continue; fi
  for alpha in ${GLP_ALPHAS:-0.2263 0.2366 0.2475}; do
    echo
    echo "################ $prop / chord-only  alpha=$alpha  (n=$NSEQ)"
    python scripts/adhoc_geodesic_steering.py \
      --config "$CONFIG" --contrast "$c" \
      --ckpt "$TRAINED/checkpoints/glp_final.pt" \
      --scaler "$TRAINED/checkpoints/rep_statistics.pt" \
      --property "$prop" --mode geodesic --n-seqs "$NSEQ" \
      --alpha "$alpha" --n-steps 1 \
      --out "$GLP_RUNS_ROOT/geosweep_${prop}_a${alpha}.npz" "$@"
  done
done
