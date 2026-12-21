#!/bin/bash
#SBATCH --job-name=glp-manifold-autointerp-prep
#SBATCH --account=bsc70
#SBATCH --qos=acc_debug
#SBATCH --partition=acc
#SBATCH --cpus-per-task=20
#SBATCH --time=00:20:00
#SBATCH --output=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.out
#SBATCH --error=/gpfs/projects/bsc70/pipelines/glp-prot/slurm_logs/%x-%j.err
#
# Manifold Region Discovery Step 4 method 1 (scripts/prep_manifold_autointerp.py):
# top-k activating examples per STABLE cluster, written as JSON + a ready-to-read
# Markdown digest. Does NOT call an LLM (no internet on compute nodes) — hand the
# .md output to an LLM afterwards (including back into a Claude Code session) to get
# the actual descriptions.
#
# Submit from the repo root:
#   sbatch scripts/launchers/submit_prep_manifold_autointerp.sh <FEATURES_NPZ> \
#       <STABILITY_JSON> <EVAL_DIR> <LAYER> <OUT_DIR> [K] [SPLIT]

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/launchers/env_mn5.sh

FEATURES="${1:?features .npz required}"
STABILITY="${2:?stability .json required}"
EVAL_DIR="${3:?eval dir required}"
LAYER="${4:?layer required}"
OUT_DIR="${5:?out dir required}"
K="${6:-20}"
SPLIT="${7:-test}"

record_launch "$(basename "$OUT_DIR")" "$@"

python scripts/prep_manifold_autointerp.py \
  --features "$FEATURES" --stability "$STABILITY" --eval-dir "$EVAL_DIR" \
  --layer "$LAYER" --out-dir "$OUT_DIR" --k "$K" --split "$SPLIT"
