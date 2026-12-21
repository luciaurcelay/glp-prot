#!/bin/bash
#SBATCH --job-name=glp-manifold-validate
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --cpus-per-task=40
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Manifold Region Discovery Step 3 (scripts/validate_manifold_regions.py): the rest
# of the validation battery beyond bootstrap stability — PCA/linear baseline,
# shuffled-column control, and (optional) held-out generalization. CPU-only.
#
# Submit from the repo root:
#   sbatch scripts/launchers/submit_validate_manifold_regions.sh <FEATURES_NPZ> \
#       <NEURON_CLUSTERS_JSON> <STABILITY_JSON> <OUT_DIR> [HELDOUT_FEATURES_NPZ] \
#       [MIN_MEAN_RECOVERY]

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

FEATURES="${1:?features .npz required}"
NEURON_CLUSTERS="${2:?neuron-clusters .json required}"
STABILITY="${3:?stability .json required}"
OUT_DIR="${4:?out dir required}"
HELDOUT_FEATURES="${5:-}"
MIN_MEAN_RECOVERY="${6:-}"

record_launch "$(basename "$OUT_DIR")" "$@"

ARGS=(--features "$FEATURES" --neuron-clusters "$NEURON_CLUSTERS" --stability "$STABILITY"
      --out-dir "$OUT_DIR")
[ -n "$HELDOUT_FEATURES" ] && ARGS+=(--heldout-features "$HELDOUT_FEATURES")
[ -n "$MIN_MEAN_RECOVERY" ] && ARGS+=(--min-mean-recovery "$MIN_MEAN_RECOVERY")

python scripts/validate_manifold_regions.py "${ARGS[@]}"
