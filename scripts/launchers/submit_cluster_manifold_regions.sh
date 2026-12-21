#!/bin/bash
#SBATCH --job-name=glp-manifold-cluster
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --cpus-per-task=40
#SBATCH --time=00:30:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Manifold Region Discovery Step 2 (scripts/cluster_manifold_regions.py): fits the
# conditional co-activation graph over NEURONS (GraphicalLassoCV — CPU-only, cost
# scales with n_neurons^3 per lasso iteration and n_rows for the covariance, not with
# HDBSCAN's own cost, which now runs on a small (n_neurons, embedding_dim) matrix).
# Run once per arm (point --features at a glp/sae/rawh extraction) for Step 2b's
# convergent-validation comparison.
#
# Submit from the repo root:
#   sbatch scripts/launchers/submit_cluster_manifold_regions.sh <FEATURES_NPZ> <OUT_DIR> \
#       [MCS_GRID] [MS_GRID] [FINAL_MCS] [FINAL_MS] [EMBEDDING_DIM]
#   sbatch scripts/launchers/submit_cluster_manifold_regions.sh \
#       runs/uniref50_500m_4096_d24/metrics/manifold_regions_glp_u0.9_block12_protein_n8.npz \
#       runs/uniref50_500m_4096_d24 "3,5,10,20" "none,3,5" 5 none 10

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

FEATURES="${1:?features .npz required}"
OUT_DIR="${2:?out dir required}"
MCS_GRID="${3:-3,5,10,20}"
MS_GRID="${4:-none,3,5}"
FINAL_MCS="${5:-}"
FINAL_MS="${6:-}"
EMBEDDING_DIM="${7:-10}"

record_launch "$(basename "$OUT_DIR")" "$@"

ARGS=(--features "$FEATURES" --out-dir "$OUT_DIR"
      --min-cluster-size-grid "$MCS_GRID" --min-samples-grid "$MS_GRID"
      --embedding-dim "$EMBEDDING_DIM")
[ -n "$FINAL_MCS" ] && ARGS+=(--min-cluster-size "$FINAL_MCS")
[ -n "$FINAL_MS" ] && ARGS+=(--min-samples "$FINAL_MS")

python scripts/cluster_manifold_regions.py "${ARGS[@]}"
