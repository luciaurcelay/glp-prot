#!/bin/bash
#SBATCH --job-name=glp-manifold-fit
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --cpus-per-task=20
#SBATCH --time=00:30:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Manifold Region Discovery Step 3b (scripts/project_and_fit_manifold.py): project a
# validated neuron-cluster subspace's proteins, fit + validate an intrinsic
# coordinate, classify its shape (curve/loop/simplex/hierarchy). No GPU needed UNLESS
# --path-plausibility is passed (needs the GLP model) — add `#SBATCH --gres=gpu:1`
# yourself (or `sbatch --gres=gpu:1 ...`) when using it.
#
# Shape-selecting and optional flags (--target-property, --periodic,
# --target-concepts, --parent-concept/--child-concepts, --heldout-features,
# --path-plausibility + --config/--ckpt/--scaler, ...) go as EXTRA args after the
# five positionals — see project_and_fit_manifold.py's own docstring for the full set.
#
# Submit from the repo root:
#   sbatch scripts/launchers/submit_project_fit_manifold.sh <FEATURES_NPZ> <STABILITY_JSON> \
#       <CLUSTER_ID> <EVAL_DIR> <LAYER> <OUT_DIR> [extra project_and_fit_manifold.py args...]
#   sbatch scripts/launchers/submit_project_fit_manifold.sh \
#       runs/x/metrics/manifold_regions_glp_u0.9_block12_protein_n8.npz \
#       runs/x/metrics/manifold_stability_....json 3 \
#       /gpfs/.../swissprot/processed 4 runs/x \
#       --target-property gravy --heldout-features runs/x/metrics/..._valid.npz

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

FEATURES="${1:?features .npz required}"
STABILITY="${2:?stability .json required}"
CLUSTER_ID="${3:?cluster id required}"
EVAL_DIR="${4:?eval dir required}"
LAYER="${5:?layer required}"
OUT_DIR="${6:?out dir required}"
shift $(( $# < 6 ? $# : 6 ))

record_launch "$(basename "$OUT_DIR")" "$FEATURES" "$STABILITY" "$CLUSTER_ID" "$EVAL_DIR" "$LAYER" "$@"

python scripts/project_and_fit_manifold.py \
  --features "$FEATURES" --stability "$STABILITY" --cluster-id "$CLUSTER_ID" \
  --eval-dir "$EVAL_DIR" --layer "$LAYER" --out-dir "$OUT_DIR" "$@"
