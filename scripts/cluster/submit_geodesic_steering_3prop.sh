#!/bin/bash
#SBATCH --job-name=glp-geo3
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Geodesic steering at scale, all three Banerjee properties, both formulations against
# the chord at matched effect (scripts/adhoc_geodesic_steering.py).
#
# 40 held-out starts per property -- the full set the canonical masked-Gibbs runs use, so
# the behaviour-space numbers sit on the same starting proteins as the decoded ones.
#
# READ THE INSTABILITY ARM AS AN APPROXIMATION. GRAVY and charge are per-residue means so
# E[property] under the model's marginals is exact; the instability index is a sum over
# DIPEPTIDES and a masked LM gives marginals, not the joint over adjacent pairs, so that
# arm is mean-field and assumes adjacent positions independent. They are not.
#
# Cheap mode first per property, so a 2h timeout cannot cost both.
#
#   sbatch scripts/cluster/submit_geodesic_steering_3prop.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/env_mn5.sh

CONFIG="${GLP_STEER_CONFIG:-configs/configs_lucia/esm8m_500m_4096_d24.yaml}"
TRAINED="${GLP_TRAINED_RUN:-$GLP_RUNS_ROOT/uniref50_500m_4096_d24}"
R="$GLP_RUNS_ROOT/steering_crg"
NSEQ="${GLP_NSEQ:-40}"

OUT_TAG="${GLP_OUT_TAG:-}"          # "" = 8M (the canonical run); "_650m" for the 650M host

declare -A CONTRAST=(
  [gravy]="${GLP_CONTRAST_GRAVY:-$R/steering_diffmean_hydro_bidir_n40/gravy_contrast.json}"
  [charge]="${GLP_CONTRAST_CHARGE:-$R/steering_diffmean_charge/charge_contrast.json}"
  [instability]="${GLP_CONTRAST_INSTABILITY:-$R/steering_diffmean_instability/instability_contrast.json}"
)

# The 650M host (same experiment, ESM-2-650M layer 18). The contrasts were built in
# Aug 2026 for the decoded 650M steering runs and live under the steering-clone config's
# output_dir; the checkpoint is crg562661's, group-readable, per that config's header.
#   GLP_STEER_CONFIG=configs/esm650m_100m_4096_d24_steer.yaml \
#   GLP_TRAINED_RUN=$GLP_RUNS_ROOT/esm650m_100m_4096_d24 GLP_OUT_TAG=_650m \
#   GLP_CONTRAST_GRAVY=$GLP_RUNS_ROOT/esm650m_100m_4096_d24_steer/steering_diffmean_hydro_650m_hydro_up_n40/gravy_contrast.json \
#   GLP_CONTRAST_CHARGE=$GLP_RUNS_ROOT/esm650m_100m_4096_d24_steer/steering_diffmean_charge_650m_charge_bidir_n40/charge_contrast.json \
#   GLP_CONTRAST_INSTABILITY=$GLP_RUNS_ROOT/esm650m_100m_4096_d24_steer/steering_diffmean_instability_650m_instability_bidir_n40/instability_contrast.json \
#   sbatch scripts/cluster/submit_geodesic_steering_3prop.sh

for prop in ${GLP_PROPS:-gravy charge instability}; do
  c="${CONTRAST[$prop]}"
  if [ ! -f "$c" ]; then echo "!!! no contrast for $prop at $c -- skipping" >&2; continue; fi
  for mode in geodesic levelset; do
    echo
    echo "################ $prop / $mode  (n=$NSEQ)"
    python scripts/adhoc_geodesic_steering.py \
      --config "$CONFIG" --contrast "$c" \
      --ckpt "$TRAINED/checkpoints/glp_final.pt" \
      --scaler "$TRAINED/checkpoints/rep_statistics.pt" \
      --property "$prop" --mode "$mode" --n-seqs "$NSEQ" \
      --out "$GLP_RUNS_ROOT/geosteer_${prop}_${mode}${OUT_TAG}.npz" "$@"
  done
done
