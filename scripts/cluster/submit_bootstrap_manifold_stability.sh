#!/bin/bash
#SBATCH --job-name=glp-manifold-stability
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#
# Manifold Region Discovery Step 3 (scripts/bootstrap_manifold_stability.py): ~200x
# protein-level bootstrap resample + rerun HDBSCAN, so this is ~200x one Step-2
# clustering call — CPU-only but the dominant cost. Start with --n-resamples well
# below 200 on a small extraction (few hundred proteins) to gauge wall-clock before
# committing to the full 200 at production scale; bump --time accordingly.
#
# Submit from the repo root:
#   sbatch scripts/cluster/submit_bootstrap_manifold_stability.sh <FEATURES_NPZ> \
#       <OUT_DIR> <MIN_CLUSTER_SIZE> [MIN_SAMPLES] [N_RESAMPLES] [MIN_MEAN_RECOVERY]

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/cluster/env_mn5.sh

FEATURES="${1:?features .npz required}"
OUT_DIR="${2:?out dir required}"
MIN_CLUSTER_SIZE="${3:?min_cluster_size required}"
MIN_SAMPLES="${4:-none}"
N_RESAMPLES="${5:-200}"
MIN_MEAN_RECOVERY="${6:-0.5}"

record_launch "$(basename "$OUT_DIR")" "$@"

python scripts/bootstrap_manifold_stability.py \
  --features "$FEATURES" --out-dir "$OUT_DIR" \
  --min-cluster-size "$MIN_CLUSTER_SIZE" --min-samples "$MIN_SAMPLES" \
  --n-resamples "$N_RESAMPLES" --min-mean-recovery "$MIN_MEAN_RECOVERY"
