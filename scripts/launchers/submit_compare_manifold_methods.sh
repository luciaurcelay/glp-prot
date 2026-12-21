#!/bin/bash
#SBATCH --job-name=glp-manifold-compare
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --cpus-per-task=10
#SBATCH --time=00:20:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Manifold Region Discovery Step 2b (scripts/compare_manifold_methods.py): compares
# two independently-derived neuron-cluster structures (e.g. GLP vs SAE, or either vs
# raw-h) over the same proteins — convergence/divergence. CPU-only, cheap.
#
# Submit from the repo root:
#   sbatch scripts/launchers/submit_compare_manifold_methods.sh <FEATURES_A> <STABILITY_A> \
#       <LABEL_A> <FEATURES_B> <STABILITY_B> <LABEL_B> <OUT_DIR> [MATCH_THRESHOLD]

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

FEATURES_A="${1:?features_a .npz required}"
STABILITY_A="${2:?stability_a .json required}"
LABEL_A="${3:?label_a required}"
FEATURES_B="${4:?features_b .npz required}"
STABILITY_B="${5:?stability_b .json required}"
LABEL_B="${6:?label_b required}"
OUT_DIR="${7:?out dir required}"
MATCH_THRESHOLD="${8:-0.3}"

record_launch "$(basename "$OUT_DIR")" "$@"

python scripts/compare_manifold_methods.py \
  --features-a "$FEATURES_A" --stability-a "$STABILITY_A" --label-a "$LABEL_A" \
  --features-b "$FEATURES_B" --stability-b "$STABILITY_B" --label-b "$LABEL_B" \
  --out-dir "$OUT_DIR" --match-threshold "$MATCH_THRESHOLD"
