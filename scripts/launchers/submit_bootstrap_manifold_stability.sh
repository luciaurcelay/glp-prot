#!/bin/bash
#SBATCH --job-name=glp-manifold-stability
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --cpus-per-task=40
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Manifold Region Discovery Step 3 (scripts/bootstrap_manifold_stability.py): ~200x
# protein-level bootstrap resample, each one refitting the FULL Step-2 pipeline
# (GraphicalLassoCV + graph embedding + HDBSCAN) — CPU-only but now noticeably
# heavier per resample than the old HDBSCAN-only bootstrap (each resample is its own
# GraphicalLassoCV fit). Start with --n-resamples well below 200 on a small
# extraction to gauge wall-clock before committing to the full 200; a full-scale run
# past acc_debug's own time cap needs `sbatch --qos=<other> --time=<longer>` overrides
# on top of this script, same convention as submit_pipeline.sh.
#
# Submit from the repo root:
#   sbatch scripts/launchers/submit_bootstrap_manifold_stability.sh <FEATURES_NPZ> \
#       <OUT_DIR> <MIN_CLUSTER_SIZE> [MIN_SAMPLES] [N_RESAMPLES] [MIN_MEAN_RECOVERY] \
#       [EMBEDDING_DIM]

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

FEATURES="${1:?features .npz required}"
OUT_DIR="${2:?out dir required}"
MIN_CLUSTER_SIZE="${3:?min_cluster_size required}"
MIN_SAMPLES="${4:-none}"
N_RESAMPLES="${5:-200}"
MIN_MEAN_RECOVERY="${6:-0.5}"
EMBEDDING_DIM="${7:-10}"

record_launch "$(basename "$OUT_DIR")" "$@"

python scripts/bootstrap_manifold_stability.py \
  --features "$FEATURES" --out-dir "$OUT_DIR" \
  --min-cluster-size "$MIN_CLUSTER_SIZE" --min-samples "$MIN_SAMPLES" \
  --n-resamples "$N_RESAMPLES" --min-mean-recovery "$MIN_MEAN_RECOVERY" \
  --embedding-dim "$EMBEDDING_DIM"
